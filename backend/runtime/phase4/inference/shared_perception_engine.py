"""
Phase 4 Unified Shared Perception Engine.

Executes the 9-stage visual perception pipeline with strict 8 GB VRAM discipline
(never loading CLIP, R3D, OSNet, BLIP, MARS, and Qwen3 simultaneously) and zero
duplicate video decoding:

  1. Video Decoding (single pass, preserves original timestamps & SHA256)
  2. Shared Visual Feature Extraction (Phase 1 SharedVideoEngine, cached)
  3. Advanced Object Detection (SSDLite320 MobileNetV3 COCO -> unload)
  4. Multi-Object Tracking + Identity Association (ByteStyle + OSNet-AIN CPU)
  5. Action Recognition (Verified R3D-18 Kinetics-400 -> unload)
  6. Frame Captioning (Local BLIP-base FP16 -> unload)
  7. Temporal Event Description Aggregation
  8. Event-to-Object Visual Grounding
  9. Visual Evidence Storage (SQLite + JSONL)
"""

from __future__ import annotations

import hashlib
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ENHANCED_ROOT = Path(__file__).resolve().parents[2]
if str(ENHANCED_ROOT) not in sys.path:
    sys.path.insert(0, str(ENHANCED_ROOT))

from phase4.shared_perception.action_recognition.recognizer import (
    R3D18ActionRecognizer,
    TemporalActionRecord,
)
from phase4.shared_perception.event_object_grounding.grounder import (
    EventObjectGrounder,
    EventObjectGroundingLink,
)
from phase4.shared_perception.evidence_store.store import (
    VisualEvidenceRecord,
    VisualEvidenceStore,
)
from phase4.shared_perception.identity_association.associator import (
    ObjectIdentityAssociationModule,
    ObjectIdentityHypothesis,
)
from phase4.shared_perception.object_detection.detector import (
    AdvancedObjectDetector,
    DetectionRecord,
)
from phase4.shared_perception.object_tracking.tracker import (
    ByteStyleMultiObjectTracker,
    ObjectTrackRecord,
)
from phase4.shared_perception.video_captioning.captioner import (
    AggregatedEventCaption,
    BLIPFrameCaptioner,
    FrameCaptionRecord,
)
from pretrained.registry import ModelRegistry, configure_offline_cache
from shared_engine.gpu_manager import SequentialGPUManager
from shared_engine.representation_bus import (
    OSNetReIDWrapper,
    SharedVideoEngine,
    SharedVideoRepresentation,
)
from shared_engine.video_decoder import VideoDecoder


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class UnifiedPerceptionOutput:
    """Structured perception bundle consumable by all 12 SceneMindX features."""

    video_id: str
    video_path: str
    video_sha256: str
    video_duration_seconds: float
    fps: float
    image_width: int
    image_height: int
    sampled_frame_ids: List[int]
    sampled_timestamps: List[float]
    shared_video_rep: Optional[SharedVideoRepresentation]
    detections: List[DetectionRecord]
    tracks: List[ObjectTrackRecord]
    identity_hypotheses: List[ObjectIdentityHypothesis]
    actions: List[TemporalActionRecord]
    frame_captions: List[FrameCaptionRecord]
    event_descriptions: List[AggregatedEventCaption]
    grounding_links: List[EventObjectGroundingLink]
    evidence_store_path: Optional[str]
    stage_vram_telemetry: List[Dict[str, Any]] = field(default_factory=list)
    stage_timings_sec: Dict[str, float] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "video_sha256": self.video_sha256,
            "video_duration_seconds": self.video_duration_seconds,
            "image_size": [self.image_width, self.image_height],
            "num_sampled_frames": len(self.sampled_frame_ids),
            "num_detections": len(self.detections),
            "num_tracks": len(self.tracks),
            "num_identity_hypotheses": len(self.identity_hypotheses),
            "num_action_clips": len(self.actions),
            "num_frame_captions": len(self.frame_captions),
            "num_event_descriptions": len(self.event_descriptions),
            "num_grounding_links": len(self.grounding_links),
            "evidence_store_path": self.evidence_store_path,
            "stage_timings_sec": self.stage_timings_sec,
            "stage_vram_telemetry": self.stage_vram_telemetry,
        }


class SharedPerceptionEngine:
    """Unified Phase 4 perception orchestrator reusing Phase 1 GPU Manager & SharedVideoEngine."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        gpu_manager: Optional[SequentialGPUManager] = None,
        shared_video_engine: Optional[SharedVideoEngine] = None,
        offline: bool = True,
        prefer_cuda: bool = True,
        enable_blip: bool = True,
    ) -> None:
        self.registry = registry or ModelRegistry()
        configure_offline_cache(self.registry.bundle_root, offline=offline)
        self.gpu = gpu_manager or (
            shared_video_engine.gpu
            if shared_video_engine is not None
            else SequentialGPUManager(prefer_cuda=prefer_cuda)
        )
        self.shared_video_engine = shared_video_engine or SharedVideoEngine(
            registry=self.registry, gpu_manager=self.gpu, offline=offline
        )
        self.device = self.gpu.device
        self.enable_blip = enable_blip

        # Lazy-initialized perception components
        self.detector = AdvancedObjectDetector(device=self.device)
        self.tracker = ByteStyleMultiObjectTracker()
        self.identity_assoc = ObjectIdentityAssociationModule()
        self.action_recognizer = R3D18ActionRecognizer(device=self.device, use_fp16=(self.device == "cuda"))
        self.captioner = BLIPFrameCaptioner(device=self.device, use_fp16=(self.device == "cuda"))
        self.grounder = EventObjectGrounder()
        self._osnet: Optional[OSNetReIDWrapper] = None

    def _get_osnet_cpu(self) -> Optional[OSNetReIDWrapper]:
        """Run OSNet-AIN ONNX on CPU to avoid any VRAM contention."""
        if self._osnet is not None:
            return self._osnet
        osnet_path = self.registry.osnet_onnx()
        if osnet_path.exists():
            self._osnet = OSNetReIDWrapper(osnet_path, use_gpu=False)
        return self._osnet

    def _record_vram(self, label: str, log: List[Dict[str, Any]]) -> None:
        snap = self.gpu.record(label)
        log.append(snap.to_dict())

    def process_video(
        self,
        video_path: str | Path,
        evidence_db_path: Optional[str | Path] = None,
        max_sampled_frames: int = 32,
        caption_stride: int = 4,
        run_shared_phase1_rep: bool = True,
        mock_detections: Optional[Sequence[DetectionRecord]] = None,
        event_windows: Optional[Sequence[Tuple[str, float, float]]] = None,
    ) -> UnifiedPerceptionOutput:
        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video not found: {vpath}")

        vram_log: List[Dict[str, Any]] = []
        timings: Dict[str, float] = {}

        # ------------------------------------------------------------------
        # Stage 1: Video Decoding (single pass, preserves original timestamps)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        v_sha = _sha256_file(vpath)
        decoded = VideoDecoder(max_detection_frames=max_sampled_frames).decode(vpath)
        frames_rgb = decoded.sampled_frames_rgb
        frame_ids = list(decoded.sampled_frame_indices)
        timestamps = list(decoded.sampled_timestamps)
        meta = decoded.metadata
        dur = max(1e-3, float(meta.duration_seconds))
        timings["1_video_decoding"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_1_decoded", vram_log)

        # ------------------------------------------------------------------
        # Stage 2: Shared Visual Feature Extraction (Phase 1 SharedVideoEngine)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        shared_rep: Optional[SharedVideoRepresentation] = None
        if run_shared_phase1_rep:
            shared_rep = self.shared_video_engine.process_video(vpath, run_detection=False)
            # Release Phase 1 perception encoders before running Phase 4 sequential models
            self.gpu.unload_all()
        timings["2_shared_visual_features"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_2_shared_features_released", vram_log)

        # ------------------------------------------------------------------
        # Stage 3: Advanced Object Detection (SSDLite320 -> unload)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        if mock_detections is not None:
            detections = list(mock_detections)
        else:
            detections = self.detector.detect_frames(frames_rgb, frame_ids, timestamps)
            self.detector.unload()
        timings["3_object_detection"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_3_detection_released", vram_log)

        # ------------------------------------------------------------------
        # Stage 4: Multi-Object Tracking + OSNet Appearance + Identity Association
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        det_embs: Dict[str, np.ndarray] = {}
        osnet = self._get_osnet_cpu()
        if osnet is not None and detections:
            frame_lookup = {fid: fr for fid, fr in zip(frame_ids, frames_rgb)}
            person_dets = [d for d in detections if d.class_name == "person" and d.frame_id in frame_lookup]
            crops, crop_ids = [], []
            for d in person_dets:
                fr = frame_lookup[d.frame_id]
                x1, y1, x2, y2 = [int(round(v)) for v in d.bbox_xyxy]
                crop = fr[max(0, y1) : max(1, y2), max(0, x1) : max(1, x2)]
                if crop.size > 0:
                    crops.append(crop)
                    crop_ids.append(d.detection_id)
            if crops:
                embs = osnet.encode_crops(crops)
                for cid, vec in zip(crop_ids, embs):
                    det_embs[cid] = vec

        tracks, track_embs = self.tracker.track(detections, appearance_embeddings=det_embs)
        diag_px = float(np.hypot(meta.width, meta.height))
        identity_hyps = self.identity_assoc.associate_tracklets(
            tracks, track_embeddings=track_embs, image_diag_pixels=diag_px
        )
        timings["4_tracking_and_identity"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_4_tracking_identity", vram_log)

        # ------------------------------------------------------------------
        # Stage 5: Action Recognition (Verified R3D-18 Kinetics-400 -> unload)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        actions = self.action_recognizer.recognize_actions(frames_rgb, frame_ids, timestamps)
        self.action_recognizer.unload()
        timings["5_action_recognition"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_5_action_released", vram_log)

        # ------------------------------------------------------------------
        # Stage 6: Frame Captioning (Local BLIP-base FP16 -> unload)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        cap_idxs = list(range(0, len(frames_rgb), max(1, caption_stride)))
        cap_frames = [frames_rgb[i] for i in cap_idxs]
        cap_fids = [frame_ids[i] for i in cap_idxs]
        cap_ts = [timestamps[i] for i in cap_idxs]
        if self.enable_blip:
            frame_captions = self.captioner.caption_frames(
                cap_frames, cap_fids, cap_ts, allow_fallback_if_missing=True
            )
            self.captioner.unload()
        else:
            frame_captions = self.captioner.caption_frames(
                cap_frames, cap_fids, cap_ts, allow_fallback_if_missing=True
            )
            self.captioner.unload()
        timings["6_frame_captioning"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_6_blip_released", vram_log)

        # ------------------------------------------------------------------
        # Stage 7: Temporal Event Description Aggregation
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        if event_windows is None:
            n_ev = 4
            edges = np.linspace(0.0, dur, n_ev + 1)
            event_windows = [
                (f"evt_{i + 1:03d}", float(edges[i]), float(edges[i + 1])) for i in range(n_ev)
            ]
        event_descriptions = BLIPFrameCaptioner.aggregate_event_descriptions(
            event_windows=event_windows,
            frame_captions=frame_captions,
            action_records=actions,
            detections=detections,
        )
        timings["7_event_aggregation"] = round(time.perf_counter() - t0, 3)

        # ------------------------------------------------------------------
        # Stage 8: Event-to-Object Visual Grounding
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        grounding_links = self.grounder.ground_events_to_objects(event_descriptions, tracks)
        timings["8_event_object_grounding"] = round(time.perf_counter() - t0, 3)

        # ------------------------------------------------------------------
        # Stage 9: Visual Evidence Storage (SQLite + JSONL)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        stored_db_path: Optional[str] = None
        if evidence_db_path is not None:
            store = VisualEvidenceStore(evidence_db_path)
            ev_records: List[VisualEvidenceRecord] = []
            for ev in event_descriptions:
                ev_dets = [
                    d for d in detections if ev.start_seconds - 0.25 <= d.timestamp_seconds <= ev.end_seconds + 0.25
                ]
                ev_trks = [
                    t.track_id for t in tracks if t.last_timestamp >= ev.start_seconds and t.first_timestamp <= ev.end_seconds
                ]
                ev_acts = [
                    {"action": a.top1_action, "confidence": a.top1_confidence}
                    for a in actions
                    if a.end_seconds >= ev.start_seconds and a.start_seconds <= ev.end_seconds
                ]
                first_fid = ev.frame_captions[0].frame_id if ev.frame_captions else (frame_ids[0] if frame_ids else 0)
                ev_records.append(
                    VisualEvidenceRecord(
                        video_id=meta.video_id,
                        video_sha256=v_sha,
                        frame_id=first_fid,
                        original_timestamp=ev.start_seconds,
                        event_id=ev.event_id,
                        event_category=ev_acts[0]["action"] if ev_acts else "general_event",
                        event_description=ev.event_description,
                        object_ids=sorted({d.class_name for d in ev_dets}),
                        track_ids=sorted(set(ev_trks)),
                        bounding_boxes=[list(d.bbox_xyxy) for d in ev_dets[:10]],
                        action_predictions=ev_acts[:5],
                        caption_references=[c.caption_id for c in ev.frame_captions],
                        model_provenance=ev.source_models,
                        confidence=ev.confidence,
                        uncertainty=round(max(0.10, 1.0 - ev.confidence), 4),
                    )
                )
            store.insert_many(ev_records)
            stored_db_path = str(Path(evidence_db_path))
        timings["9_evidence_storage"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_9_complete", vram_log)

        return UnifiedPerceptionOutput(
            video_id=meta.video_id,
            video_path=str(vpath),
            video_sha256=v_sha,
            video_duration_seconds=dur,
            fps=float(meta.fps),
            image_width=int(meta.width),
            image_height=int(meta.height),
            sampled_frame_ids=frame_ids,
            sampled_timestamps=timestamps,
            shared_video_rep=shared_rep,
            detections=detections,
            tracks=tracks,
            identity_hypotheses=identity_hyps,
            actions=actions,
            frame_captions=frame_captions,
            event_descriptions=event_descriptions,
            grounding_links=grounding_links,
            evidence_store_path=stored_db_path,
            stage_vram_telemetry=vram_log,
            stage_timings_sec=timings,
        )

    def release_gpu(self) -> Dict[str, Any]:
        self.detector.unload()
        self.action_recognizer.unload()
        self.captioner.unload()
        self.gpu.unload_all()
        return self.gpu.summary()
