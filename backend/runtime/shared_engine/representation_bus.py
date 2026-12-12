"""Shared Video Processing Engine & Representation Bus.

Computes and caches reusable representations ONCE per video:
- Visual embeddings: CLIP ViT-B/32 (512-d)
- Motion embeddings: R3D-18 Kinetics-400 (512-d)
- Object detections: SSDLite320 MobileNetV3-Large (COCO 91 classes)
- Object appearance embeddings: CLIP crop embeddings + optional OSNet-AIN (persons only)
- Heuristic online tracklets & chronological temporal index
- Memoized CLIP & all-MiniLM-L6-v2 text embeddings
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from inference.feature_math import cos_sim, unit
from pretrained.registry import ModelRegistry, configure_offline_cache
from shared_engine.gpu_manager import SequentialGPUManager
from shared_engine.schemas import (
    EventSegment,
    ObjectDetection,
    ObjectTrack,
    TrackObservation,
    VideoMetadata,
)
from shared_engine.video_decoder import DecodedVideoPackage, VideoDecoder


def _clip_projected(value: Any):
    import torch

    if torch.is_tensor(value):
        return value
    if hasattr(value, "pooler_output") and value.pooler_output is not None:
        return value.pooler_output
    if isinstance(value, (tuple, list)) and torch.is_tensor(value[0]):
        return value[0]
    raise TypeError(f"Unexpected CLIP projected output type: {type(value)}")


def _box_iou_xywh(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(1e-8, aw * ah + bw * bh - inter)
    return float(inter / union)


class OSNetReIDWrapper:
    """Optional person-only appearance encoder using bundled osnet_ain_msmt17.onnx."""

    def __init__(self, onnx_path: Path, use_gpu: bool = False) -> None:
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        try:
            self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        except Exception:
            self.session = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        self.input_name = self.session.get_inputs()[0].name
        self.providers = self.session.get_providers()

    def encode_crops(self, crops: List[np.ndarray], batch: int = 32) -> np.ndarray:
        if not crops:
            return np.empty((0, 512), dtype=np.float32)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        out = []
        for j in range(0, len(crops), batch):
            arr = (
                np.stack(
                    [cv2.resize(im, (128, 256), interpolation=cv2.INTER_LINEAR) for im in crops[j : j + batch]]
                ).astype(np.float32)
                / 255.0
            )
            arr = (arr - mean) / std
            x = np.ascontiguousarray(arr.transpose(0, 3, 1, 2))
            z = np.asarray(self.session.run(None, {self.input_name: x})[0], dtype=np.float32)
            out.append(unit(z))
        return np.concatenate(out, axis=0).astype(np.float32)


@dataclass
class SharedVideoRepresentation:
    """Cached multi-modal video representation shared across Features 01–12."""

    metadata: VideoMetadata
    # Visual-temporal tensors (CLIP 512 + R3D-18 512 = 1024):
    visual_bins_16: np.ndarray  # (16, 1024) float32
    bin_bounds_16: List[Tuple[float, float]]
    visual_bins_8: np.ndarray  # (8, 1024) float32
    bin_bounds_8: List[Tuple[float, float]]
    # Sampled frame timestamps & references:
    sampled_frame_indices: List[int]
    sampled_timestamps: List[float]
    # Object detections & embeddings:
    detections: List[ObjectDetection] = field(default_factory=list)
    detection_clip_embeddings: Dict[str, np.ndarray] = field(default_factory=dict)
    detection_osnet_embeddings: Dict[str, np.ndarray] = field(default_factory=dict)
    # Heuristic online tracklets (NOT validated long-term identity):
    tracks: List[ObjectTrack] = field(default_factory=list)
    # Chronological temporal index (populated as events are produced):
    events: List[EventSegment] = field(default_factory=list)
    # Encoder / capability flags:
    osnet_enabled: bool = False
    osnet_providers: List[str] = field(default_factory=list)
    detector_enabled: bool = False
    warnings: List[str] = field(default_factory=list)

    def set_events(self, events: List[EventSegment]) -> None:
        self.events = sorted(events, key=lambda e: (e.start_seconds, e.end_seconds))

    def detections_in_interval(self, start_s: float, end_s: float, pad_s: float = 0.25) -> List[ObjectDetection]:
        return [
            d
            for d in self.detections
            if (start_s - pad_s) <= d.timestamp_seconds <= (end_s + pad_s)
        ]

    def tracks_in_interval(self, start_s: float, end_s: float) -> List[ObjectTrack]:
        return [
            t
            for t in self.tracks
            if not (t.end_seconds < start_s or t.start_seconds > end_s)
        ]

    def events_in_interval(self, start_s: float, end_s: float) -> List[EventSegment]:
        return [
            e
            for e in self.events
            if not (e.end_seconds < start_s or e.start_seconds > end_s)
        ]


class SharedVideoEngine:
    """Unified perception engine managing offline encoders, caching, and GPU memory."""

    STAGE_NAME = "perception"

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        gpu_manager: Optional[SequentialGPUManager] = None,
        offline: bool = True,
        det_score_threshold: float = 0.30,
        max_detection_frames: int = 24,
    ) -> None:
        self.registry = registry or ModelRegistry()
        configure_offline_cache(self.registry.bundle_root, offline=offline)
        self.gpu = gpu_manager or SequentialGPUManager(prefer_cuda=True)
        self.offline = offline
        self.det_score_threshold = det_score_threshold
        self.decoder = VideoDecoder(max_detection_frames=max_detection_frames)

        self._clip = None
        self._clip_processor = None
        self._r3d = None
        self._r3d_transform = None
        self._detector = None
        self._detector_categories: List[str] = []
        self._minilm_tok = None
        self._minilm = None
        self._osnet: Optional[OSNetReIDWrapper] = None
        self._osnet_error: Optional[str] = None

        # Reusable caches:
        self._video_cache: Dict[str, SharedVideoRepresentation] = {}
        self._clip_text_cache: Dict[str, np.ndarray] = {}
        self._minilm_text_cache: Dict[str, np.ndarray] = {}
        self._decode_count: int = 0

    @property
    def decode_count(self) -> int:
        return self._decode_count

    def _ensure_stage(self) -> None:
        self.gpu.enter_stage(self.STAGE_NAME)
        self.gpu.register_unloader(self.STAGE_NAME, self.unload_models)

    def _load_clip(self) -> None:
        if self._clip is not None:
            return
        self._ensure_stage()
        import torch
        from transformers import CLIPModel, CLIPProcessor

        snap = self.registry.clip_snapshot()
        src = str(snap) if (snap and snap.is_dir()) else "openai/clip-vit-base-patch32"
        self._clip = (
            CLIPModel.from_pretrained(src, local_files_only=self.offline)
            .to(self.gpu.device)
            .eval()
        )
        self._clip.requires_grad_(False)
        self._clip_processor = CLIPProcessor.from_pretrained(src, local_files_only=self.offline)
        self.gpu.record("loaded:clip_vit_b32")

    def _load_r3d(self) -> None:
        if self._r3d is not None:
            return
        self._ensure_stage()
        import torch
        from torch import nn
        from torchvision.models.video import R3D_18_Weights, r3d_18

        weights = R3D_18_Weights.KINETICS400_V1
        w_file = self.registry.r3d18_weights()
        if w_file.is_file():
            model = r3d_18(weights=None)
            state = torch.load(str(w_file), map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
        else:
            model = r3d_18(weights=weights)
        model.fc = nn.Identity()
        model.requires_grad_(False)
        self._r3d = model.to(self.gpu.device).eval()
        self._r3d_transform = weights.transforms()
        self.gpu.record("loaded:r3d_18")

    def _load_detector(self) -> None:
        if self._detector is not None:
            return
        self._ensure_stage()
        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self._detector_categories = list(weights.meta["categories"])
        w_file = self.registry.ssdlite320_weights()
        if w_file.is_file():
            net = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
            state = torch.load(str(w_file), map_location="cpu", weights_only=True)
            net.load_state_dict(state, strict=True)
        else:
            net = ssdlite320_mobilenet_v3_large(weights=weights)
        net.requires_grad_(False)
        self._detector = net.to(self.gpu.device).eval()
        self.gpu.record("loaded:ssdlite320")

    def _load_osnet(self) -> None:
        if self._osnet is not None or self._osnet_error is not None:
            return
        onnx_path = self.registry.osnet_onnx()
        if not onnx_path.is_file():
            self._osnet_error = f"Missing OSNet ONNX at {onnx_path}"
            return
        try:
            # Keep OSNet lightweight on CPU (or CUDA if desired); CPU avoids ORT CUDA arena contention with PyTorch on 8 GB VRAM
            self._osnet = OSNetReIDWrapper(onnx_path, use_gpu=False)
        except Exception as exc:
            self._osnet_error = repr(exc)

    def _load_minilm(self) -> None:
        if self._minilm is not None:
            return
        self._ensure_stage()
        from transformers import AutoModel, AutoTokenizer

        snap = self.registry.minilm_snapshot()
        src = str(snap) if (snap and snap.is_dir()) else "sentence-transformers/all-MiniLM-L6-v2"
        self._minilm_tok = AutoTokenizer.from_pretrained(src, local_files_only=self.offline)
        self._minilm = (
            AutoModel.from_pretrained(src, local_files_only=self.offline)
            .to(self.gpu.device)
            .eval()
        )
        self._minilm.requires_grad_(False)
        self.gpu.record("loaded:all_minilm_l6_v2")

    def unload_models(self) -> None:
        self._clip = None
        self._clip_processor = None
        self._r3d = None
        self._r3d_transform = None
        self._detector = None
        self._minilm = None
        self._minilm_tok = None
        self._osnet = None
        self._osnet_error = None

    def encode_images_clip(self, images: List[np.ndarray], batch: int = 32) -> np.ndarray:
        if not images:
            return np.empty((0, 512), dtype=np.float32)
        self._load_clip()
        import torch
        from torch.nn import functional as F

        amp_ctx = (
            torch.autocast("cuda", dtype=torch.float16)
            if self.gpu.device == "cuda"
            else nullcontext()
        )
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), batch):
                pil_imgs = [Image.fromarray(np.ascontiguousarray(im)) for im in images[i : i + batch]]
                px = self._clip_processor(images=pil_imgs, return_tensors="pt")["pixel_values"].to(
                    self.gpu.device
                )
                with amp_ctx:
                    z = _clip_projected(self._clip.get_image_features(pixel_values=px))
                out.append(F.normalize(z.float(), dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    def encode_texts_clip(self, texts: List[str], batch: int = 64) -> np.ndarray:
        if not texts:
            return np.empty((0, 512), dtype=np.float32)
        missing = [t for t in dict.fromkeys(texts) if t not in self._clip_text_cache]
        if missing:
            self._load_clip()
            import torch
            from torch.nn import functional as F

            amp_ctx = (
                torch.autocast("cuda", dtype=torch.float16)
                if self.gpu.device == "cuda"
                else nullcontext()
            )
            with torch.inference_mode():
                for i in range(0, len(missing), batch):
                    chunk = missing[i : i + batch]
                    inp = self._clip_processor(
                        text=chunk, padding=True, truncation=True, max_length=77, return_tensors="pt"
                    )
                    with amp_ctx:
                        z = _clip_projected(
                            self._clip.get_text_features(
                                input_ids=inp["input_ids"].to(self.gpu.device),
                                attention_mask=inp["attention_mask"].to(self.gpu.device),
                            )
                        )
                    embs = F.normalize(z.float(), dim=-1).cpu().numpy().astype(np.float32)
                    for txt, vec in zip(chunk, embs):
                        self._clip_text_cache[txt] = vec
        return np.stack([self._clip_text_cache[t] for t in texts], axis=0).astype(np.float32)

    def encode_texts_minilm(self, texts: List[str], batch: int = 64) -> np.ndarray:
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        missing = [t for t in dict.fromkeys(texts) if t not in self._minilm_text_cache]
        if missing:
            self._load_minilm()
            import torch
            from torch.nn import functional as F

            with torch.inference_mode():
                for i in range(0, len(missing), batch):
                    chunk = missing[i : i + batch]
                    inp = self._minilm_tok(
                        chunk, padding=True, truncation=True, max_length=128, return_tensors="pt"
                    ).to(self.gpu.device)
                    h = self._minilm(**inp).last_hidden_state.float()
                    mask = inp["attention_mask"].unsqueeze(-1)
                    pooled = F.normalize((h * mask).sum(1) / mask.sum(1).clamp_min(1), dim=-1)
                    embs = pooled.cpu().numpy().astype(np.float32)
                    for txt, vec in zip(chunk, embs):
                        self._minilm_text_cache[txt] = vec
        return np.stack([self._minilm_text_cache[t] for t in texts], axis=0).astype(np.float32)

    def encode_clips_r3d(self, clips: List[np.ndarray], batch: int = 4) -> np.ndarray:
        if not clips:
            return np.empty((0, 512), dtype=np.float32)
        self._load_r3d()
        import torch
        from torch.nn import functional as F

        amp_ctx = (
            torch.autocast("cuda", dtype=torch.float16)
            if self.gpu.device == "cuda"
            else nullcontext()
        )
        out = []
        with torch.inference_mode():
            for i in range(0, len(clips), batch):
                xx = torch.from_numpy(np.stack(clips[i : i + batch])).permute(0, 1, 4, 2, 3).contiguous()
                xx = self._r3d_transform(xx).to(self.gpu.device)
                with amp_ctx:
                    z = self._r3d(xx)
                out.append(F.normalize(z.float(), dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    def _run_detections_and_tracks(
        self, pkg: DecodedVideoPackage
    ) -> Tuple[
        List[ObjectDetection],
        Dict[str, np.ndarray],
        Dict[str, np.ndarray],
        List[ObjectTrack],
        bool,
        List[str],
        List[str],
    ]:
        import torch

        warnings: List[str] = []
        self._load_detector()
        self._load_osnet()
        if self._osnet_error:
            warnings.append(f"OSNet unavailable ({self._osnet_error}); using CLIP + motion only.")

        detections: List[ObjectDetection] = []
        crops_rgb: List[np.ndarray] = []
        det_ids: List[str] = []
        person_crops: List[np.ndarray] = []
        person_det_ids: List[str] = []

        det_counter = 0
        with torch.inference_mode():
            for frame_rgb, frame_idx, ts in zip(
                pkg.sampled_frames_rgb, pkg.sampled_frame_indices, pkg.sampled_timestamps
            ):
                fh, fw = frame_rgb.shape[:2]
                tensor_im = (
                    torch.from_numpy(frame_rgb.copy()).permute(2, 0, 1).float().to(self.gpu.device)
                    / 255.0
                )
                pred = self._detector([tensor_im])[0]
                boxes = pred["boxes"].cpu().numpy()
                labels = pred["labels"].cpu().numpy()
                scores = pred["scores"].cpu().numpy()

                for box, lab_idx, sc in zip(boxes, labels, scores):
                    if float(sc) < self.det_score_threshold:
                        continue
                    idx_int = int(lab_idx)
                    if idx_int >= len(self._detector_categories):
                        continue
                    cat = self._detector_categories[idx_int]
                    if cat in ("N/A", "__background__"):
                        continue
                    x1, y1, x2, y2 = [float(v) for v in box]
                    ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
                    ix2, iy2 = min(fw, int(round(x2))), min(fh, int(round(y2)))
                    if (ix2 - ix1) < 8 or (iy2 - iy1) < 8:
                        continue
                    crop = cv2.resize(frame_rgb[iy1:iy2, ix1:ix2], (224, 224), interpolation=cv2.INTER_AREA)
                    det_id = f"det_{det_counter:04d}"
                    det_counter += 1
                    bw = (ix2 - ix1) / max(1.0, float(fw))
                    bh = (iy2 - iy1) / max(1.0, float(fh))
                    bx = ix1 / max(1.0, float(fw))
                    by = iy1 / max(1.0, float(fh))

                    detections.append(
                        ObjectDetection(
                            detection_id=det_id,
                            frame_index=int(frame_idx),
                            timestamp_seconds=float(ts),
                            label=cat,
                            score=float(sc),
                            bbox_xywh_norm=(bx, by, bw, bh),
                            bbox_xyxy_px=(float(ix1), float(iy1), float(ix2), float(iy2)),
                            has_clip_embedding=True,
                            has_osnet_embedding=(cat == "person" and self._osnet is not None),
                        )
                    )
                    crops_rgb.append(crop)
                    det_ids.append(det_id)
                    if cat == "person" and self._osnet is not None:
                        person_crops.append(crop)
                        person_det_ids.append(det_id)

        clip_map: Dict[str, np.ndarray] = {}
        if crops_rgb:
            embs = self.encode_images_clip(crops_rgb)
            for did, vec in zip(det_ids, embs):
                clip_map[did] = vec

        osnet_map: Dict[str, np.ndarray] = {}
        if person_crops and self._osnet is not None:
            reid_embs = self._osnet.encode_crops(person_crops)
            for did, vec in zip(person_det_ids, reid_embs):
                osnet_map[did] = vec

        # Build lightweight heuristic online tracklets (same-label greedy IoU + appearance association)
        tracks: List[ObjectTrack] = []
        active_last_emb: List[np.ndarray] = []
        active_last_osnet: List[Optional[np.ndarray]] = []
        for det in detections:
            best_idx = -1
            best_score = -1.0
            det_clip = clip_map[det.detection_id]
            det_osnet = osnet_map.get(det.detection_id)
            for t_idx, tr in enumerate(tracks):
                if tr.label != det.label:
                    continue
                last_obs = tr.observations[-1]
                if det.frame_index <= last_obs.frame_index:
                    continue
                if (det.timestamp_seconds - last_obs.timestamp_seconds) > 5.0:
                    continue
                box_iou = _box_iou_xywh(last_obs.bbox_xywh_norm, det.bbox_xywh_norm)
                app_sim = float(cos_sim(active_last_emb[t_idx], det_clip))
                if det_osnet is not None and active_last_osnet[t_idx] is not None:
                    reid_sim = float(cos_sim(active_last_osnet[t_idx], det_osnet))
                    score = 0.45 * box_iou + 0.25 * app_sim + 0.30 * reid_sim
                else:
                    score = 0.55 * box_iou + 0.45 * app_sim
                if score > best_score and (box_iou >= 0.15 or app_sim >= 0.80):
                    best_score = score
                    best_idx = t_idx

            obs = TrackObservation(
                frame_index=det.frame_index,
                timestamp_seconds=det.timestamp_seconds,
                bbox_xywh_norm=det.bbox_xywh_norm,
                score=det.score,
                detection_id=det.detection_id,
            )
            if best_idx >= 0:
                tr = tracks[best_idx]
                tr.observations.append(obs)
                tr.end_seconds = max(tr.end_seconds, det.timestamp_seconds)
                active_last_emb[best_idx] = unit(0.5 * active_last_emb[best_idx] + 0.5 * det_clip)
                if det_osnet is not None and active_last_osnet[best_idx] is not None:
                    active_last_osnet[best_idx] = unit(
                        0.5 * active_last_osnet[best_idx] + 0.5 * det_osnet
                    )
            else:
                tr = ObjectTrack(
                    track_id=f"obj_{len(tracks) + 1:03d}",
                    label=det.label,
                    is_person=(det.label == "person"),
                    start_seconds=det.timestamp_seconds,
                    end_seconds=det.timestamp_seconds,
                    observations=[obs],
                )
                tracks.append(tr)
                active_last_emb.append(det_clip)
                active_last_osnet.append(det_osnet)

        osnet_ok = self._osnet is not None
        osnet_prov = self._osnet.providers if self._osnet is not None else []
        return detections, clip_map, osnet_map, tracks, osnet_ok, osnet_prov, warnings

    def process_video(
        self,
        video_path: str | Path,
        run_detection: bool = True,
        force_recompute: bool = False,
    ) -> SharedVideoRepresentation:
        """Decode and encode a video ONCE and return its cached SharedVideoRepresentation."""
        path = Path(video_path).resolve()
        cache_key = f"{path}|{path.stat().st_size if path.is_file() else 0}|{int(path.stat().st_mtime) if path.is_file() else 0}|{run_detection}"
        if not force_recompute and cache_key in self._video_cache:
            return self._video_cache[cache_key]

        pkg = self.decoder.decode(path)
        self._decode_count += 1

        clip_16 = self.encode_images_clip(pkg.previews_16)
        r3d_16 = self.encode_clips_r3d(pkg.clips_16)
        visual_16 = np.concatenate([clip_16, r3d_16], axis=1).astype(np.float32)

        clip_8 = self.encode_images_clip(pkg.previews_8)
        r3d_8 = self.encode_clips_r3d(pkg.clips_8)
        visual_8 = np.concatenate([clip_8, r3d_8], axis=1).astype(np.float32)

        detections: List[ObjectDetection] = []
        clip_map: Dict[str, np.ndarray] = {}
        osnet_map: Dict[str, np.ndarray] = {}
        tracks: List[ObjectTrack] = []
        osnet_ok = False
        osnet_prov: List[str] = []
        warnings: List[str] = []

        if run_detection:
            (
                detections,
                clip_map,
                osnet_map,
                tracks,
                osnet_ok,
                osnet_prov,
                warnings,
            ) = self._run_detections_and_tracks(pkg)

        rep = SharedVideoRepresentation(
            metadata=pkg.metadata,
            visual_bins_16=visual_16,
            bin_bounds_16=pkg.bin_bounds_16,
            visual_bins_8=visual_8,
            bin_bounds_8=pkg.bin_bounds_8,
            sampled_frame_indices=pkg.sampled_frame_indices,
            sampled_timestamps=pkg.sampled_timestamps,
            detections=detections,
            detection_clip_embeddings=clip_map,
            detection_osnet_embeddings=osnet_map,
            tracks=tracks,
            osnet_enabled=osnet_ok,
            osnet_providers=osnet_prov,
            detector_enabled=run_detection,
            warnings=warnings,
        )
        self._video_cache[cache_key] = rep
        return rep
