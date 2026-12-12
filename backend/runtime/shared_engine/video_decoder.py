"""Unified Video Decoder for SceneMindX_Enhanced.

Supports common formats (.mp4, .avi, .mov, .mkv, .webm), preserves original frame
timestamps, handles unreadable/corrupt video files gracefully, and produces
both temporal bin clips (for CLIP + R3D-18) and uniformly sampled RGB frames
(for SSDLite320 object detection & OSNet crop extraction) in a controlled pass.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from shared_engine.schemas import VideoMetadata

SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg"}


class VideoDecodeError(RuntimeError):
    """Raised when a video file cannot be opened, decoded, or lacks valid frames."""


@dataclass
class DecodedVideoPackage:
    metadata: VideoMetadata
    # For 16-bin V7/V8/V10 models:
    clips_16: List[np.ndarray]  # 16 x (8, 224, 224, 3) uint8 RGB
    previews_16: List[np.ndarray]  # 16 x (224, 224, 3) uint8 RGB
    bin_bounds_16: List[Tuple[float, float]]  # exact seconds (start, end)
    # For 8-bin V10 VideoQA / HDEAP models:
    clips_8: List[np.ndarray]  # 8 x (8, 224, 224, 3) uint8 RGB
    previews_8: List[np.ndarray]  # 8 x (224, 224, 3) uint8 RGB
    bin_bounds_8: List[Tuple[float, float]]
    # Sampled full-res (or capped 640px) frames with original timestamps for detection/tracking:
    sampled_frames_rgb: List[np.ndarray]
    sampled_frame_indices: List[int]
    sampled_timestamps: List[float]


def compute_video_fingerprint(path: Path) -> str:
    stat = path.stat()
    h = hashlib.sha256()
    h.update(str(path.resolve()).encode("utf-8"))
    h.update(f"|{stat.st_size}|{int(stat.st_mtime)}".encode("utf-8"))
    with open(path, "rb") as f:
        h.update(f.read(65536))
    return h.hexdigest()[:16]


def _extract_bins_from_cap(
    cap: cv2.VideoCapture,
    frame_count: int,
    fps: float,
    bins: int,
    clip_len: int = 8,
    resize_wh: Tuple[int, int] = (224, 224),
) -> Tuple[List[np.ndarray], List[np.ndarray], List[Tuple[float, float]]]:
    stride = max(1, min(3, round(fps / 15.0)))
    stride = min(stride, max(1, (frame_count - 1) // max(1, clip_len - 1)))
    duration = frame_count / fps

    clips: List[np.ndarray] = []
    previews: List[np.ndarray] = []
    bounds: List[Tuple[float, float]] = []

    for b_idx, center in enumerate((np.arange(bins) + 0.5) * frame_count / bins):
        start_f = int(
            np.clip(
                round(center - (clip_len - 1) * stride / 2.0),
                0,
                max(0, frame_count - 1 - (clip_len - 1) * stride),
            )
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        frames: List[np.ndarray] = []
        span = (clip_len - 1) * stride + 1
        for j in range(span):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if j % stride == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(cv2.resize(rgb, resize_wh, interpolation=cv2.INTER_AREA))
        if len(frames) < 1:
            raise VideoDecodeError(f"Unreadable temporal bin {b_idx} at frame {start_f}")
        while len(frames) < clip_len:
            frames.append(frames[-1])
        clip_arr = np.stack(frames[:clip_len], axis=0).astype(np.uint8)
        clips.append(clip_arr)
        previews.append(clip_arr[clip_len // 2])
        bounds.append((float(b_idx * duration / bins), float((b_idx + 1) * duration / bins)))

    return clips, previews, bounds


def _decode_with_pyav_fallback(
    video_path: Path,
    max_detection_frames: int = 24,
    max_det_side: int = 640,
) -> DecodedVideoPackage:
    """Fallback decoder using PyAV when OpenCV cannot decode a stream/codec."""
    try:
        import av
    except ImportError as exc:
        raise VideoDecodeError(
            f"OpenCV failed to decode {video_path.name} and PyAV fallback is unavailable."
        ) from exc

    all_frames: List[np.ndarray] = []
    all_ts: List[float] = []
    fps = 0.0
    width = 0
    height = 0
    try:
        with av.open(str(video_path)) as container:
            if not container.streams.video:
                raise VideoDecodeError(f"No video stream found in {video_path.name}")
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 25.0
            for idx, frame in enumerate(container.decode(stream)):
                rgb = frame.to_ndarray(format="rgb24")
                if height == 0:
                    height, width = rgb.shape[:2]
                ts = (
                    float(frame.pts * stream.time_base)
                    if (frame.pts is not None and stream.time_base is not None)
                    else idx / max(fps, 1e-3)
                )
                all_frames.append(rgb)
                all_ts.append(ts)
    except VideoDecodeError:
        raise
    except Exception as exc:
        raise VideoDecodeError(f"PyAV failed to decode {video_path.name}: {exc}") from exc

    n = len(all_frames)
    if n < 2:
        raise VideoDecodeError(f"Video {video_path.name} has insufficient frames ({n}).")
    duration = max(all_ts[-1] + 1.0 / max(fps, 1.0), n / max(fps, 1.0))

    def _sample_bins(bins: int, clip_len: int = 8):
        clips, previews, bounds = [], [], []
        stride = max(1, min(3, round(fps / 15.0)))
        stride = min(stride, max(1, (n - 1) // max(1, clip_len - 1)))
        for b_idx, center in enumerate((np.arange(bins) + 0.5) * n / bins):
            start_f = int(
                np.clip(
                    round(center - (clip_len - 1) * stride / 2.0),
                    0,
                    max(0, n - 1 - (clip_len - 1) * stride),
                )
            )
            fs = []
            for j in range(clip_len):
                f_idx = min(n - 1, start_f + j * stride)
                fs.append(cv2.resize(all_frames[f_idx], (224, 224), interpolation=cv2.INTER_AREA))
            arr = np.stack(fs, axis=0).astype(np.uint8)
            clips.append(arr)
            previews.append(arr[clip_len // 2])
            bounds.append((float(b_idx * duration / bins), float((b_idx + 1) * duration / bins)))
        return clips, previews, bounds

    clips_16, prev_16, bounds_16 = _sample_bins(16, 8)
    clips_8, prev_8, bounds_8 = _sample_bins(8, 8)

    det_count = min(max_detection_frames, n)
    det_indices = sorted(set(np.linspace(0, n - 1, det_count).round().astype(int).tolist()))
    det_frames: List[np.ndarray] = []
    det_ts: List[float] = []
    for fi in det_indices:
        rgb = all_frames[fi]
        h, w = rgb.shape[:2]
        scale = min(1.0, max_det_side / max(h, w))
        if scale < 1.0:
            rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))))
        det_frames.append(rgb)
        det_ts.append(float(all_ts[fi]))

    meta = VideoMetadata(
        video_id=compute_video_fingerprint(video_path),
        path=str(video_path.resolve()),
        fps=float(fps),
        frame_count=n,
        duration_seconds=float(duration),
        width=int(width),
        height=int(height),
        decoder_backend="pyav",
    )
    return DecodedVideoPackage(
        metadata=meta,
        clips_16=clips_16,
        previews_16=prev_16,
        bin_bounds_16=bounds_16,
        clips_8=clips_8,
        previews_8=prev_8,
        bin_bounds_8=bounds_8,
        sampled_frames_rgb=det_frames,
        sampled_frame_indices=det_indices,
        sampled_timestamps=det_ts,
    )


class VideoDecoder:
    """Decodes videos consistently with timestamp preservation and fallback error handling."""

    def __init__(self, max_detection_frames: int = 24, max_det_side: int = 640) -> None:
        self.max_detection_frames = max_detection_frames
        self.max_det_side = max_det_side

    def decode(self, video_path: str | Path) -> DecodedVideoPackage:
        path = Path(video_path)
        if not path.is_file():
            raise VideoDecodeError(f"Video file not found: {path}")
        if path.stat().st_size == 0:
            raise VideoDecodeError(f"Video file is empty (0 bytes): {path}")

        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                return _decode_with_pyav_fallback(
                    path, self.max_detection_frames, self.max_det_side
                )
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            if frame_count < 2 or not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
                cap.release()
                return _decode_with_pyav_fallback(
                    path, self.max_detection_frames, self.max_det_side
                )

            clips_16, prev_16, bounds_16 = _extract_bins_from_cap(cap, frame_count, fps, bins=16, clip_len=8)
            clips_8, prev_8, bounds_8 = _extract_bins_from_cap(cap, frame_count, fps, bins=8, clip_len=8)

            det_count = min(self.max_detection_frames, frame_count)
            det_indices = sorted(
                set(np.linspace(0, frame_count - 1, det_count).round().astype(int).tolist())
            )
            det_frames: List[np.ndarray] = []
            det_ts: List[float] = []
            valid_indices: List[int] = []
            for fi in det_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                # Prefer container timestamp if valid, otherwise exact frame_index / fps
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ts = (pos_ms / 1000.0) if (fi > 0 and pos_ms > 0.0) else (fi / fps)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                scale = min(1.0, self.max_det_side / max(h, w))
                if scale < 1.0:
                    rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))))
                det_frames.append(rgb)
                det_ts.append(float(ts))
                valid_indices.append(fi)

            if not det_frames:
                raise VideoDecodeError(f"Could not decode any detection frames from {path.name}")

            meta = VideoMetadata(
                video_id=compute_video_fingerprint(path),
                path=str(path.resolve()),
                fps=float(fps),
                frame_count=int(frame_count),
                duration_seconds=float(frame_count / fps),
                width=int(width),
                height=int(height),
                decoder_backend="opencv",
            )
            return DecodedVideoPackage(
                metadata=meta,
                clips_16=clips_16,
                previews_16=prev_16,
                bin_bounds_16=bounds_16,
                clips_8=clips_8,
                previews_8=prev_8,
                bin_bounds_8=bounds_8,
                sampled_frames_rgb=det_frames,
                sampled_frame_indices=valid_indices,
                sampled_timestamps=det_ts,
            )
        except VideoDecodeError:
            raise
        except Exception:
            cap.release()
            return _decode_with_pyav_fallback(
                path, self.max_detection_frames, self.max_det_side
            )
        finally:
            cap.release()
