"""
Temporal Token Builder, Event Representation Store, and Shared Evidence Reference System.

Converts a single Phase 1 SharedVideoRepresentation (CLIP + R3D-18 + SSDLite320 +
OSNet tracklets + MiniLM) into aligned temporal event tokens and PyTorch tensors
shared across Feature 02 (Multi-Event), Feature 03 (Event Sequence), and
Feature 07 (Event Chain) with zero duplicate video decoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np
import torch

from phase3.pretrained.encoder_bridge import Phase3PretrainedBridge
from phase3.shared_temporal_engine.schemas import EvidenceReference, TemporalEventToken
from shared_engine.representation_bus import SharedVideoRepresentation


class SharedEvidenceReferenceSystem:
    """Central registry of video-traceable evidence references for a video."""

    def __init__(self, video_id: str, video_duration_seconds: float) -> None:
        self.video_id = video_id
        self.video_duration_seconds = max(1e-4, float(video_duration_seconds))
        self._refs: Dict[str, EvidenceReference] = {}

    def register(
        self,
        start_seconds: float,
        end_seconds: float,
        frame_indices: Optional[List[int]] = None,
        object_labels: Optional[List[str]] = None,
        track_ids: Optional[List[str]] = None,
        source_models: Optional[List[str]] = None,
        note: str = "",
        evidence_id: Optional[str] = None,
    ) -> EvidenceReference:
        s = max(0.0, min(self.video_duration_seconds - 1e-3, float(start_seconds)))
        e = max(s + 1e-3, min(self.video_duration_seconds, float(end_seconds)))
        eid = evidence_id or f"evref_{len(self._refs) + 1:04d}_{uuid.uuid4().hex[:6]}"
        ref = EvidenceReference(
            evidence_id=eid,
            video_id=self.video_id,
            start_seconds=round(s, 4),
            end_seconds=round(e, 4),
            frame_indices=list(frame_indices or []),
            object_labels=sorted(set(object_labels or [])),
            track_ids=sorted(set(track_ids or [])),
            source_models=list(source_models or ["CLIP-ViT-B/32", "R3D-18"]),
            note=note,
        )
        self._refs[eid] = ref
        return ref

    def get(self, evidence_id: str) -> EvidenceReference:
        return self._refs[evidence_id]

    def all_refs(self) -> List[EvidenceReference]:
        return list(self._refs.values())


@dataclass
class EventRepresentationStore:
    """Shared container of aligned event tokens, tensors, and evidence references."""

    video_id: str
    video_duration_seconds: float
    events: List[TemporalEventToken]
    clip_embeddings: torch.Tensor        # [N, 512] float32 L2-normalized
    r3d_embeddings: torch.Tensor         # [N, 512] float32 L2-normalized
    text_embeddings: torch.Tensor        # [N, 384] float32 L2-normalized
    temporal_boxes: torch.Tensor         # [N, 4]   (norm_start, norm_end, norm_center, norm_dur)
    evidence_system: SharedEvidenceReferenceSystem
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def num_events(self) -> int:
        return len(self.events)

    def get_event(self, event_id: str) -> TemporalEventToken:
        for ev in self.events:
            if ev.event_id == event_id:
                return ev
        raise KeyError(f"Event ID not found: {event_id}")

    def event_index(self, event_id: str) -> int:
        for idx, ev in enumerate(self.events):
            if ev.event_id == event_id:
                return idx
        raise KeyError(f"Event ID not found: {event_id}")


def _l2_normalize_np(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-8 else arr


class TemporalTokenBuilder:
    """Builds EventRepresentationStore from SharedVideoRepresentation or explicit event specs."""

    def __init__(self, bridge: Optional[Phase3PretrainedBridge] = None) -> None:
        self.bridge = bridge

    def build_from_representation(
        self,
        rep: SharedVideoRepresentation,
        custom_events: Optional[Sequence[Dict[str, object]]] = None,
        num_default_segments: int = 5,
    ) -> EventRepresentationStore:
        """
        Construct unified temporal event tokens from a cached SharedVideoRepresentation.

        If `custom_events` (e.g. from Feature 01 Automatic Event Timeline or user spans)
        are supplied, uses those exact timestamps; otherwise derives non-degenerate
        multi-segment temporal proposals from the video's frame/motion timeline.
        """
        dur = max(1e-3, float(rep.metadata.duration_seconds))
        vid = rep.metadata.video_id
        ev_sys = SharedEvidenceReferenceSystem(vid, dur)

        frame_times = np.asarray(rep.sampled_timestamps, dtype=np.float32)
        frame_indices = list(rep.sampled_frame_indices)
        vis_bins = np.asarray(rep.visual_bins_16, dtype=np.float32)  # [16, 1024] = [CLIP 512 | R3D 512]
        bin_bounds = list(rep.bin_bounds_16)

        # Determine candidate event intervals [(start_s, end_s, desc, source, conf)]
        raw_specs: List[Tuple[float, float, str, str, float]] = []
        if custom_events:
            for idx, item in enumerate(custom_events):
                s = max(0.0, min(dur - 1e-3, float(item["start_seconds"])))
                e = max(s + 1e-3, min(dur, float(item["end_seconds"])))
                desc = str(item.get("description") or f"Observed video event {idx + 1}")
                src = str(item.get("proposal_source") or "external_event_proposal")
                conf = float(item.get("confidence", 0.65))
                raw_specs.append((s, e, desc, src, conf))
        else:
            n_seg = max(3, min(num_default_segments, max(3, len(frame_times) // 4)))
            edges = np.linspace(0.0, dur, n_seg + 1)
            for idx in range(n_seg):
                s = float(edges[idx])
                e = float(edges[idx + 1])
                if e <= s + 1e-3:
                    continue
                raw_specs.append(
                    (
                        s,
                        e,
                        f"Video temporal segment {idx + 1} ({s:.2f}s-{e:.2f}s)",
                        "shared_temporal_segmentation",
                        0.55,
                    )
                )

        # Sort chronologically by (start, end)
        raw_specs.sort(key=lambda x: (x[0], x[1]))

        events: List[TemporalEventToken] = []
        clip_list: List[np.ndarray] = []
        r3d_list: List[np.ndarray] = []
        box_list: List[List[float]] = []
        descriptions: List[str] = []

        for idx, (s, e, desc, src, conf) in enumerate(raw_specs, start=1):
            in_span = np.where((frame_times >= s - 1e-4) & (frame_times <= e + 1e-4))[0]
            if len(in_span) == 0 and len(frame_times) > 0:
                nearest = int(np.argmin(np.abs(frame_times - 0.5 * (s + e))))
                in_span = np.asarray([nearest], dtype=np.int64)
            matched_frame_ids = [
                int(frame_indices[int(k)]) if int(k) < len(frame_indices) else int(k)
                for k in in_span.tolist()
            ]

            # Pool overlapping 16-bin visual representations (CLIP [:512] and R3D [512:])
            matched_bins = [
                vis_bins[b_idx]
                for b_idx, (bs, be) in enumerate(bin_bounds)
                if be >= s and bs <= e and b_idx < len(vis_bins)
            ]
            if matched_bins:
                pooled = np.mean(matched_bins, axis=0)
                c_vec = _l2_normalize_np(pooled[:512])
                r_vec = _l2_normalize_np(pooled[512:1024])
            elif vis_bins.ndim == 2 and len(vis_bins) > 0:
                pooled = vis_bins.mean(axis=0)
                c_vec = _l2_normalize_np(pooled[:512])
                r_vec = _l2_normalize_np(pooled[512:1024])
            else:
                c_vec = np.zeros((512,), dtype=np.float32)
                r_vec = np.zeros((512,), dtype=np.float32)

            # Collect overlapping detected objects and tracklets using Phase 1 helpers
            objs: List[str] = [d.label for d in rep.detections_in_interval(s, e)]
            tracks: List[str] = []
            for tr in rep.tracks_in_interval(s, e):
                tracks.append(tr.track_id)
                objs.append(tr.label)

            unique_objs = sorted(set(objs))
            unique_tracks = sorted(set(tracks))
            enriched_desc = desc
            if unique_objs and "objects:" not in desc.lower():
                enriched_desc = f"{desc} [objects: {', '.join(unique_objs[:5])}]"

            ev_id = f"evt_{idx:03d}"
            ev_ref = ev_sys.register(
                start_seconds=s,
                end_seconds=e,
                frame_indices=matched_frame_ids,
                object_labels=unique_objs,
                track_ids=unique_tracks,
                source_models=["CLIP-ViT-B/32", "R3D-18", "SSDLite320", "all-MiniLM-L6-v2"],
                note=f"Event token {ev_id} from {src}",
                evidence_id=f"evref_{ev_id}",
            )

            ns = float(np.clip(s / dur, 0.0, 1.0))
            ne = float(np.clip(e / dur, ns + 1e-4, 1.0))
            nc = 0.5 * (ns + ne)
            nd = max(1e-4, ne - ns)

            events.append(
                TemporalEventToken(
                    event_id=ev_id,
                    description=enriched_desc,
                    start_seconds=round(s, 4),
                    end_seconds=round(e, 4),
                    norm_start=round(ns, 6),
                    norm_end=round(ne, 6),
                    duration_seconds=round(e - s, 4),
                    related_objects=unique_objs,
                    track_ids=unique_tracks,
                    proposal_source=src,
                    confidence=round(float(np.clip(conf, 0.0, 1.0)), 4),
                    evidence_ref=ev_ref,
                )
            )
            clip_list.append(c_vec)
            r3d_list.append(r_vec)
            box_list.append([ns, ne, nc, nd])
            descriptions.append(enriched_desc)

        clip_t = torch.from_numpy(np.stack(clip_list, axis=0)) if clip_list else torch.zeros((0, 512))
        r3d_t = torch.from_numpy(np.stack(r3d_list, axis=0)) if r3d_list else torch.zeros((0, 512))
        box_t = torch.tensor(box_list, dtype=torch.float32) if box_list else torch.zeros((0, 4))

        if self.bridge is not None and descriptions:
            text_t = self.bridge.encode_texts_minilm(descriptions)
        else:
            text_t = torch.zeros((len(events), 384), dtype=torch.float32)

        return EventRepresentationStore(
            video_id=vid,
            video_duration_seconds=dur,
            events=events,
            clip_embeddings=clip_t,
            r3d_embeddings=r3d_t,
            text_embeddings=text_t,
            temporal_boxes=box_t,
            evidence_system=ev_sys,
            metadata={
                "num_frames_decoded": int(len(frame_times)),
                "num_visual_bins_16": int(len(bin_bounds)),
                "num_tracks": int(len(rep.tracks)),
            },
        )

    @staticmethod
    def build_synthetic_store(
        video_id: str = "synthetic_vid_001",
        duration_seconds: float = 30.0,
        event_specs: Optional[Sequence[Tuple[float, float, str, List[str]]]] = None,
        seed: int = 42,
    ) -> EventRepresentationStore:
        """
        Build a deterministic synthetic EventRepresentationStore strictly for
        unit/architecture/shape/ordering software tests (NOT real-video evaluation).
        """
        rng = np.random.default_rng(seed)
        specs = list(
            event_specs
            or [
                (0.0, 6.0, "Person enters room with backpack", ["person", "backpack"]),
                (5.0, 12.0, "Person places backpack on table", ["person", "backpack", "table"]),
                (14.0, 20.0, "Person opens laptop on table", ["person", "laptop", "table"]),
                (22.0, 28.0, "Person walks toward exit door", ["person", "door"]),
            ]
        )
        ev_sys = SharedEvidenceReferenceSystem(video_id, duration_seconds)
        events: List[TemporalEventToken] = []
        clip_list, r3d_list, text_list, box_list = [], [], [], []

        base_clip = _l2_normalize_np(rng.standard_normal(512))
        base_r3d = _l2_normalize_np(rng.standard_normal(512))
        base_txt = _l2_normalize_np(rng.standard_normal(384))

        for idx, (s, e, desc, objs) in enumerate(specs, start=1):
            ev_id = f"evt_{idx:03d}"
            ev_ref = ev_sys.register(
                start_seconds=s,
                end_seconds=e,
                frame_indices=[idx * 10, idx * 10 + 5],
                object_labels=objs,
                track_ids=[f"trk_{o}" for o in objs[:2]],
                source_models=["SYNTHETIC_SOFTWARE_TEST_ONLY"],
                note="Synthetic test token (not real video)",
                evidence_id=f"evref_{ev_id}",
            )
            ns = max(0.0, min(1.0, s / duration_seconds))
            ne = max(ns + 1e-4, min(1.0, e / duration_seconds))
            events.append(
                TemporalEventToken(
                    event_id=ev_id,
                    description=desc,
                    start_seconds=s,
                    end_seconds=e,
                    norm_start=round(ns, 6),
                    norm_end=round(ne, 6),
                    duration_seconds=round(e - s, 4),
                    related_objects=objs,
                    track_ids=[f"trk_{o}" for o in objs[:2]],
                    proposal_source="synthetic_unit_test",
                    confidence=0.8,
                    evidence_ref=ev_ref,
                )
            )
            # Smoothly drifting synthetic embeddings so adjacent events have plausible continuity
            alpha = 0.65
            base_clip = _l2_normalize_np(alpha * base_clip + (1 - alpha) * rng.standard_normal(512))
            base_r3d = _l2_normalize_np(alpha * base_r3d + (1 - alpha) * rng.standard_normal(512))
            base_txt = _l2_normalize_np(alpha * base_txt + (1 - alpha) * rng.standard_normal(384))
            clip_list.append(base_clip.copy())
            r3d_list.append(base_r3d.copy())
            text_list.append(base_txt.copy())
            box_list.append([ns, ne, 0.5 * (ns + ne), ne - ns])

        return EventRepresentationStore(
            video_id=video_id,
            video_duration_seconds=duration_seconds,
            events=events,
            clip_embeddings=torch.from_numpy(np.stack(clip_list, axis=0)),
            r3d_embeddings=torch.from_numpy(np.stack(r3d_list, axis=0)),
            text_embeddings=torch.from_numpy(np.stack(text_list, axis=0)),
            temporal_boxes=torch.tensor(box_list, dtype=torch.float32),
            evidence_system=ev_sys,
            metadata={"synthetic_test_only": True},
        )
