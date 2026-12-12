"""Enhanced MARS ONNX inference helper for Feature 11 (Partial AI Manipulation Detection).

Fixes vs original feature_11_mars_inference_v6.py (original file untouched):
1. Preserves ALL 5 ONNX outputs: fake_prob, logits, frame_contrib, patch_contrib (24x24), gate.
2. Replaces mean-pooling dilution with max_clip_fake_prob and top2_mean_clip_fake_prob (still reports mean for transparency).
3. Uses overlapping sliding-window clips (configurable clip_stride_frames, default 32 sampled frames) and aggregates overlapping frame & patch attributions smoothly.
4. Replaces per-clip z-score with video-global robust z-score (prevents false alarms inside clean clips and avoids hiding manipulation inside >50% manipulated clips).
5. Computes empirical reference percentiles from bundled pretrained/mars/usual_ranges.fp16.json.
6. Extracts spatial patch-level hotspot bounding regions (24x24 grid -> normalized xyxy) for every suspicious interval and top evidence frame.
7. Integrates with SequentialGPUManager so MARS unloads cleanly before Qwen3 loads on 8 GB VRAM.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import numpy as np
from PIL import Image

from pretrained.registry import ModelRegistry
from shared_engine.gpu_manager import SequentialGPUManager


def _preprocess_rgb(rgb: np.ndarray, size: int) -> np.ndarray:
    image = Image.fromarray(np.ascontiguousarray(rgb))
    resampling = getattr(Image, "Resampling", Image).BICUBIC
    image = image.resize((size, size), resampling)
    x = np.asarray(image, dtype=np.float32) / 255.0
    return ((np.clip(x, 0.0, 1.0) - 0.5) / 0.5).transpose(2, 0, 1).astype(np.float32)


def _decode_sampled_frames(video_path: Path, stride: int, size: int) -> Tuple[List[np.ndarray], np.ndarray]:
    frames: List[np.ndarray] = []
    times: List[float] = []
    decoded = 0
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {video_path.name}")
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        for frame in container.decode(stream):
            if decoded % stride == 0:
                frames.append(_preprocess_rgb(frame.to_ndarray(format="rgb24"), size))
                if frame.pts is not None and stream.time_base is not None:
                    times.append(float(frame.pts * stream.time_base))
                else:
                    times.append(decoded / fps if fps > 0 else float(decoded))
            decoded += 1
    if not frames:
        raise ValueError(f"No frames decoded from {video_path.name}")
    return frames, np.asarray(times, dtype=np.float64)


def _global_robust_z(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad
    if scale < 1e-6:
        scale = float(np.std(arr))
    if scale < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - med) / scale).astype(np.float32)


def _empirical_percentile(score: float, quantiles: List[float]) -> Optional[float]:
    if not quantiles:
        return None
    arr = np.asarray(quantiles, dtype=np.float64)
    idx = float(np.searchsorted(arr, score, side="right"))
    return round(100.0 * idx / len(arr), 2)


def _extract_patch_hotspot(patch_map: np.ndarray, timestamp: float) -> Dict[str, Any]:
    """Summarize a (H, W) patch attribution map into peak coordinates & normalized bbox."""
    pm = np.asarray(patch_map, dtype=np.float32)
    gh, gw = pm.shape
    flat_idx = int(np.argmax(pm))
    r, c = divmod(flat_idx, gw)
    peak_val = float(pm[r, c])
    pos_vals = pm[pm > 0]
    mean_pos = float(pos_vals.mean()) if pos_vals.size else 0.0

    # Build a localized bounding box around patches >= 70% of peak (or peak cell itself)
    if peak_val > 0:
        mask = pm >= max(0.70 * peak_val, 1e-6)
        ys, xs = np.where(mask)
        y1 = float(ys.min()) / gh
        x1 = float(xs.min()) / gw
        y2 = float(ys.max() + 1) / gh
        x2 = float(xs.max() + 1) / gw
    else:
        y1, x1 = float(r) / gh, float(c) / gw
        y2, x2 = float(r + 1) / gh, float(c + 1) / gw

    return {
        "frame_timestamp_seconds": round(float(timestamp), 4),
        "peak_patch_row": int(r),
        "peak_patch_col": int(c),
        "grid_size": int(gh),
        "peak_patch_value": round(peak_val, 6),
        "mean_positive_patch_value": round(mean_pos, 6),
        "bbox_norm_xyxy": (round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)),
    }


def _extract_suspicious_intervals(
    timestamps: np.ndarray,
    frame_contrib: np.ndarray,
    global_z: np.ndarray,
    frame_clip_max_prob: np.ndarray,
    patch_maps: np.ndarray,
    z_threshold: float = 2.0,
) -> List[Dict[str, Any]]:
    flags = [(float(global_z[i]) >= z_threshold and float(frame_contrib[i]) > 0.0) for i in range(len(timestamps))]
    # Fill single-frame gaps
    for i in range(1, len(flags) - 1):
        if not flags[i] and flags[i - 1] and flags[i + 1]:
            flags[i] = True

    intervals: List[Dict[str, Any]] = []
    start: Optional[int] = None
    median_dt = float(np.median(np.diff(timestamps))) if len(timestamps) > 1 else 0.0
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        if start is not None and (not flag or i == len(flags) - 1):
            end = i if (flag and i == len(flags) - 1) else i - 1
            if end + 1 < len(timestamps):
                right = float((timestamps[end] + timestamps[end + 1]) / 2.0)
            else:
                right = float(timestamps[end] + median_dt / 2.0)
            seg_slice = slice(start, end + 1)
            peak_local_idx = start + int(np.argmax(frame_contrib[seg_slice]))
            hotspot = _extract_patch_hotspot(patch_maps[peak_local_idx], float(timestamps[peak_local_idx]))
            intervals.append(
                {
                    "start_seconds": round(float(timestamps[start]), 3),
                    "end_seconds": round(max(float(timestamps[start]), right), 3),
                    "peak_global_z": round(float(np.max(global_z[seg_slice])), 3),
                    "peak_frame_contribution": round(float(np.max(frame_contrib[seg_slice])), 6),
                    "max_clip_fake_prob": round(float(np.max(frame_clip_max_prob[seg_slice])), 4),
                    "frames_flagged": int(end - start + 1),
                    "top_spatial_hotspot": hotspot,
                }
            )
            start = None
    return intervals


class EnhancedMARSRunner:
    """Memory-managed MARS FP16 ONNX runner preserving frame + 24x24 patch attribution."""

    STAGE_NAME = "forensics_mars"

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        gpu_manager: Optional[SequentialGPUManager] = None,
        use_gpu: bool = True,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.gpu = gpu_manager or SequentialGPUManager(prefer_cuda=use_gpu)
        self.use_gpu = use_gpu
        self.session = None
        self.providers_active: List[str] = []
        self.n_frames: int = 64
        self.frame_stride: int = 2
        self.image_size: int = 336
        self.output_names: List[str] = []
        self._usual_ranges: Dict[str, Any] = {}
        ur_path = self.registry.mars_usual_ranges_json()
        if ur_path.is_file():
            self._usual_ranges = json.loads(ur_path.read_text(encoding="utf-8"))

    def is_available(self) -> bool:
        p = self.registry.feature_checkpoint("11")
        return bool(p and p.is_file())

    def load(self) -> None:
        if self.session is not None:
            return
        model_path = self.registry.feature_checkpoint("11")
        if not model_path or not model_path.is_file():
            raise FileNotFoundError(f"MARS ONNX checkpoint not found: {model_path}")

        self.gpu.enter_stage(self.STAGE_NAME)
        self.gpu.register_unloader(self.STAGE_NAME, self.unload)

        # Ensure PyTorch CUDA DLLs are loaded first on Windows so ORT CUDAExecutionProvider resolves cuDNN/cuBLAS
        if self.use_gpu:
            try:
                import torch  # noqa: F401
            except Exception:
                pass
        import onnxruntime as ort

        if self.use_gpu and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass

        avail = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if (self.use_gpu and "CUDAExecutionProvider" in avail)
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # suppress benign Memcpy/Reciprocal warnings
        try:
            self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
        except Exception:
            self.session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        self.providers_active = list(self.session.get_providers())
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        self.n_frames = int(meta.get("n_frames", 64))
        self.frame_stride = int(meta.get("frame_stride", 2))
        self.image_size = int(meta.get("image_size", 336))
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.gpu.record("loaded:mars_fp16_onnx")

    def unload(self) -> None:
        self.session = None
        self.providers_active = []

    def analyze_video(
        self,
        video_path: str | Path,
        clip_stride_frames: Optional[int] = None,
        z_threshold: float = 2.0,
        include_full_patch_maps: bool = False,
    ) -> Dict[str, Any]:
        self.load()
        assert self.session is not None
        path = Path(video_path)
        sampled_frames, timestamps = _decode_sampled_frames(path, self.frame_stride, self.image_size)
        total_sampled = len(sampled_frames)

        step = clip_stride_frames if clip_stride_frames is not None else max(1, self.n_frames // 2)
        starts = list(range(0, max(1, total_sampled - self.n_frames + 1), step))
        if starts[-1] + self.n_frames < total_sampled:
            starts.append(max(0, total_sampled - self.n_frames))

        wanted = [
            name
            for name in ["fake_prob", "logits", "frame_contrib", "patch_contrib", "gate"]
            if name in self.output_names
        ]

        # Accumulators for overlapping clip aggregation
        frame_contrib_sum = np.zeros(total_sampled, dtype=np.float64)
        frame_count = np.zeros(total_sampled, dtype=np.float64)
        frame_clip_max_prob = np.zeros(total_sampled, dtype=np.float64)
        patch_sum: Optional[np.ndarray] = None
        clip_probs: List[float] = []
        gates: List[np.ndarray] = []

        for st in starts:
            end = min(total_sampled, st + self.n_frames)
            valid = end - st
            chunk = list(sampled_frames[st:end])
            if valid < self.n_frames:
                chunk.extend([chunk[-1].copy()] * (self.n_frames - valid))
            clip_tensor = np.stack(chunk, axis=0)[None].astype(np.float32)  # (1, 64, 3, 336, 336)
            outs = dict(
                zip(
                    wanted,
                    self.session.run(
                        wanted,
                        {"frames": clip_tensor, "n_valid": np.asarray([valid], dtype=np.int64)},
                    ),
                )
            )
            prob = float(np.asarray(outs["fake_prob"]).reshape(-1)[0])
            clip_probs.append(prob)
            fc = np.asarray(outs["frame_contrib"], dtype=np.float32)[0][:valid]
            frame_contrib_sum[st:end] += fc
            frame_count[st:end] += 1.0
            frame_clip_max_prob[st:end] = np.maximum(frame_clip_max_prob[st:end], prob)

            if "patch_contrib" in outs:
                pc = np.asarray(outs["patch_contrib"], dtype=np.float32)[0][:valid]  # (valid, 24, 24)
                if patch_sum is None:
                    patch_sum = np.zeros((total_sampled, pc.shape[1], pc.shape[2]), dtype=np.float64)
                patch_sum[st:end] += pc
            if "gate" in outs:
                gates.append(np.asarray(outs["gate"], dtype=np.float32).reshape(-1))

        denom = np.maximum(frame_count, 1.0)
        frame_contrib = (frame_contrib_sum / denom).astype(np.float32)
        global_z = _global_robust_z(frame_contrib)
        if patch_sum is not None:
            patch_maps = (patch_sum / denom[:, None, None]).astype(np.float32)
            patch_grid_shape = (int(patch_maps.shape[1]), int(patch_maps.shape[2]))
        else:
            patch_maps = np.zeros((total_sampled, 24, 24), dtype=np.float32)
            patch_grid_shape = (24, 24)

        sorted_probs = sorted(clip_probs, reverse=True)
        max_prob = float(sorted_probs[0])
        top2_prob = float(np.mean(sorted_probs[: min(2, len(sorted_probs))]))
        mean_prob = float(np.mean(sorted_probs))

        intervals = _extract_suspicious_intervals(
            timestamps=timestamps,
            frame_contrib=frame_contrib,
            global_z=global_z,
            frame_clip_max_prob=frame_clip_max_prob,
            patch_maps=patch_maps,
            z_threshold=z_threshold,
        )

        # Build top evidence frames & spatial hotspots
        order = np.argsort(-frame_contrib)[: min(10, total_sampled)]
        top_frames: List[Dict[str, Any]] = []
        top_hotspots: List[Dict[str, Any]] = []
        for idx in order:
            hs = _extract_patch_hotspot(patch_maps[int(idx)], float(timestamps[int(idx)]))
            top_hotspots.append(hs)
            top_frames.append(
                {
                    "timestamp_seconds": round(float(timestamps[int(idx)]), 4),
                    "frame_contribution": round(float(frame_contrib[int(idx)]), 6),
                    "global_z_score": round(float(global_z[int(idx)]), 3),
                    "clip_fake_prob": round(float(frame_clip_max_prob[int(idx)]), 4),
                    "peak_patch_value": hs["peak_patch_value"],
                    "peak_patch_row": hs["peak_patch_row"],
                    "peak_patch_col": hs["peak_patch_col"],
                }
            )

        full_maps_payload = None
        if include_full_patch_maps:
            full_maps_payload = [
                {
                    "timestamp_seconds": round(float(timestamps[i]), 4),
                    "patch_contrib": np.round(patch_maps[i], 5).tolist(),
                }
                for i in range(total_sampled)
            ]

        gate_summary = (
            [round(float(v), 4) for v in np.mean(np.stack(gates, axis=0), axis=0)]
            if gates
            else None
        )

        return {
            "video_name": path.name,
            "providers_active": self.providers_active,
            "clips_evaluated": len(clip_probs),
            "sampled_frames": total_sampled,
            "max_clip_fake_prob": round(max_prob, 5),
            "top2_mean_clip_fake_prob": round(top2_prob, 5),
            "mean_clip_fake_prob": round(mean_prob, 5),
            "real_reference_percentile": _empirical_percentile(
                max_prob, self._usual_ranges.get("real", [])
            ),
            "fake_reference_percentile": _empirical_percentile(
                max_prob, self._usual_ranges.get("fake", [])
            ),
            "gate_summary": gate_summary,
            "suspicious_intervals": intervals,
            "top_evidence_frames": top_frames,
            "top_spatial_hotspots": top_hotspots,
            "patch_grid_shape": patch_grid_shape,
            "patch_maps_retained_count": int(patch_maps.shape[0]),
            "full_patch_maps": full_maps_payload,
        }
