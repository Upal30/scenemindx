"""
Phase 4 Action Recognition (Verified R3D-18 Kinetics-400 Classifier).

Stage 0 Audit verified:
  - Bundled checkpoint: pretrained/torch_cache/hub/checkpoints/r3d_18-b3b3357e.pth (127.36 MiB)
  - Full classification head present: fc.weight shape = (400, 512)
  - Official vocabulary: R3D_18_Weights.KINETICS400_V1 (400 Kinetics-400 action classes)
  - Official preprocessing: 16-frame clips, 112x112 RGB, mean=(0.43216, 0.394666, 0.37645),
    std=(0.22803, 0.22145, 0.216989)

Separated cleanly from frame captioning. Uses lazy loading, FP16 autocast on CUDA,
overlapping temporal clip extraction, and explicit GPU memory release.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np
from pydantic import BaseModel, Field
import torch
import torch.nn.functional as F
from torchvision.models.video import R3D_18_Weights, r3d_18

KINETICS400_CATEGORIES: List[str] = list(
    R3D_18_Weights.KINETICS400_V1.meta.get("categories", [])
)
KINETICS_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32).reshape(1, 3, 1, 1, 1)
KINETICS_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32).reshape(1, 3, 1, 1, 1)


class ActionPrediction(BaseModel):
    action_label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    class_index: int


class TemporalActionRecord(BaseModel):
    """Action classification output for one temporal clip."""

    clip_id: str
    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., gt=0.0)
    frame_indices: List[int] = Field(default_factory=list)
    top_k_actions: List[ActionPrediction] = Field(default_factory=list)
    top1_action: str
    top1_confidence: float = Field(..., ge=0.0, le=1.0)
    vocabulary: str = "Kinetics-400 (400 classes)"
    source_model: str = "torchvision.r3d_18 (R3D_18_Weights.KINETICS400_V1)"


class R3D18ActionRecognizer:
    """Overlapping-clip Kinetics-400 action recognizer using bundled R3D-18 weights."""

    def __init__(
        self,
        device: str = "cuda",
        clip_len: int = 16,
        clip_stride: int = 8,
        top_k: int = 5,
        use_fp16: bool = True,
    ) -> None:
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.clip_len = clip_len
        self.clip_stride = max(1, clip_stride)
        self.top_k = top_k
        self.use_fp16 = bool(use_fp16 and self.device == "cuda")
        self._model: Optional[torch.nn.Module] = None

    @property
    def vocabulary(self) -> List[str]:
        return KINETICS400_CATEGORIES

    def _ensure_loaded(self) -> torch.nn.Module:
        if self._model is None:
            model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
            model.eval().to(self.device)
            self._model = model
        return self._model

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _preprocess_clip(frames_rgb: Sequence[np.ndarray]) -> torch.Tensor:
        """Convert T RGB uint8 frames to [1, 3, T, 112, 112] normalized float32 tensor."""
        resized = [cv2.resize(f, (112, 112), interpolation=cv2.INTER_LINEAR) for f in frames_rgb]
        arr = np.stack(resized, axis=0).astype(np.float32) / 255.0  # [T, H, W, 3]
        arr = np.transpose(arr, (3, 0, 1, 2))[None, ...]            # [1, 3, T, H, W]
        arr = (arr - KINETICS_MEAN) / KINETICS_STD
        return torch.from_numpy(arr)

    def extract_overlapping_clips(
        self,
        frames_rgb: Sequence[np.ndarray],
        frame_ids: Sequence[int],
        timestamps: Sequence[float],
    ) -> List[Tuple[List[np.ndarray], List[int], float, float]]:
        n = len(frames_rgb)
        if n == 0:
            return []
        clips: List[Tuple[List[np.ndarray], List[int], float, float]] = []
        if n <= self.clip_len:
            # Uniformly pad/repeat to clip_len
            idxs = np.linspace(0, n - 1, self.clip_len).round().astype(int).tolist()
            clips.append(
                (
                    [frames_rgb[i] for i in idxs],
                    [int(frame_ids[i]) for i in idxs],
                    float(timestamps[0]),
                    max(float(timestamps[-1]), float(timestamps[0]) + 1e-2),
                )
            )
            return clips

        start = 0
        while start < n:
            end = min(n, start + self.clip_len)
            sub_idxs = list(range(start, end))
            if len(sub_idxs) < self.clip_len:
                sub_idxs.extend([sub_idxs[-1]] * (self.clip_len - len(sub_idxs)))
            s_t = float(timestamps[start])
            e_t = max(float(timestamps[end - 1]), s_t + 1e-2)
            clips.append(
                (
                    [frames_rgb[i] for i in sub_idxs],
                    [int(frame_ids[i]) for i in sub_idxs],
                    s_t,
                    e_t,
                )
            )
            if end == n:
                break
            start += self.clip_stride
        return clips

    def recognize_actions(
        self,
        frames_rgb: Sequence[np.ndarray],
        frame_ids: Sequence[int],
        timestamps: Sequence[float],
        batch_size: int = 4,
    ) -> List[TemporalActionRecord]:
        clips = self.extract_overlapping_clips(frames_rgb, frame_ids, timestamps)
        if not clips:
            return []
        model = self._ensure_loaded()
        records: List[TemporalActionRecord] = []

        with torch.inference_mode():
            for b_start in range(0, len(clips), batch_size):
                batch = clips[b_start : b_start + batch_size]
                tensors = torch.cat([self._preprocess_clip(c[0]) for c in batch], dim=0).to(self.device)
                if self.use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(tensors)
                else:
                    logits = model(tensors)
                probs = F.softmax(logits.float(), dim=-1)
                top_probs, top_idxs = torch.topk(probs, k=min(self.top_k, probs.shape[-1]), dim=-1)

                for offset, (_, fids, s_t, e_t) in enumerate(batch):
                    preds = [
                        ActionPrediction(
                            action_label=KINETICS400_CATEGORIES[int(c_idx)],
                            confidence=round(float(p_val), 4),
                            class_index=int(c_idx),
                        )
                        for p_val, c_idx in zip(
                            top_probs[offset].cpu().tolist(), top_idxs[offset].cpu().tolist()
                        )
                    ]
                    records.append(
                        TemporalActionRecord(
                            clip_id=f"act_clip_{b_start + offset + 1:04d}",
                            start_seconds=round(s_t, 4),
                            end_seconds=round(e_t, 4),
                            frame_indices=fids,
                            top_k_actions=preds,
                            top1_action=preds[0].action_label,
                            top1_confidence=preds[0].confidence,
                        )
                    )
        return records
