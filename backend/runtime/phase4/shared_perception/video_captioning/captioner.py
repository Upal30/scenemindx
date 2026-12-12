"""
Phase 4 Automatic Event Captioning (BLIP-base Frame Captioning + Temporal Aggregation).

Implements:
  A. Frame Captioning via local Salesforce/blip-image-captioning-base (saved in phase4/pretrained)
  B. Temporal Caption Aggregation across event windows
  C. Caption Deduplication (lexical Jaccard similarity filtering)
  D. Event Description Generation combining frame captions + R3D-18 actions + detected objects
  E. Timestamp-aware Caption Storage & Provenance

IMPORTANT:
  - BLIP generates image captions (not complete video understanding).
  - Never invents unsupported activities; always records model provenance and confidence.
  - Strictly unloads BLIP from GPU after captioning to respect 8 GB VRAM.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
import torch

from phase4.shared_perception.action_recognition.recognizer import TemporalActionRecord
from phase4.shared_perception.object_detection.detector import DetectionRecord

import os
DEFAULT_BLIP_DIR = (
    Path(os.environ.get("SCENEMINDX_MODELS_DIR", str(Path(__file__).resolve().parents[5] / "models")))
    / "shared_pretrained"
    / "blip_image_captioning_base"
)


class FrameCaptionRecord(BaseModel):
    caption_id: str
    frame_id: int
    timestamp_seconds: float
    caption_text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    source_model: str
    is_image_level_caption: bool = True


class AggregatedEventCaption(BaseModel):
    event_id: str
    start_seconds: float
    end_seconds: float
    frame_captions: List[FrameCaptionRecord] = Field(default_factory=list)
    deduplicated_captions: List[str] = Field(default_factory=list)
    top_action_context: Optional[str] = None
    observed_objects: List[str] = Field(default_factory=list)
    event_description: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    source_models: List[str] = Field(default_factory=list)
    disclaimer: str = (
        "Aggregated from image-level BLIP captions + R3D-18 clip actions + SSDLite320 objects; "
        "not end-to-end video-language narration."
    )


def _jaccard_tokens(a: str, b: str) -> float:
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def deduplicate_captions(captions: Sequence[str], jaccard_threshold: float = 0.72) -> List[str]:
    """Remove near-duplicate consecutive or redundant frame captions."""
    kept: List[str] = []
    for raw in captions:
        txt = raw.strip()
        if not txt:
            continue
        if any(_jaccard_tokens(txt, prev) >= jaccard_threshold for prev in kept):
            continue
        kept.append(txt)
    return kept


class BLIPFrameCaptioner:
    """Lazy-loading local BLIP-base frame captioner with sequential GPU release."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        device: str = "cuda",
        use_fp16: bool = True,
        max_new_tokens: int = 28,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_BLIP_DIR
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.use_fp16 = bool(use_fp16 and self.device == "cuda")
        self.max_new_tokens = max_new_tokens
        self._processor = None
        self._model = None

    @property
    def is_available(self) -> bool:
        return (self.model_dir / "config.json").exists()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.is_available:
            raise FileNotFoundError(
                f"BLIP-base weights not found at {self.model_dir}. "
                "Captioning cannot run without local BLIP weights."
            )
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self._processor = BlipProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        dtype = torch.float16 if self.use_fp16 else torch.float32
        self._model = BlipForConditionalGeneration.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            torch_dtype=dtype,
        ).to(self.device)
        self._model.eval()

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def caption_frames(
        self,
        frames_rgb: Sequence[np.ndarray],
        frame_ids: Sequence[int],
        timestamps: Sequence[float],
        batch_size: int = 4,
        allow_fallback_if_missing: bool = True,
    ) -> List[FrameCaptionRecord]:
        if not frames_rgb:
            return []

        if not self.is_available:
            if not allow_fallback_if_missing:
                raise FileNotFoundError(f"BLIP-base missing at {self.model_dir}")
            return [
                FrameCaptionRecord(
                    caption_id=f"cap_{idx + 1:04d}",
                    frame_id=int(fid),
                    timestamp_seconds=round(float(ts), 4),
                    caption_text=f"Visual frame at {float(ts):.2f}s (BLIP captioner unavailable)",
                    confidence=0.10,
                    source_model="caption_fallback_no_blip_weights",
                )
                for idx, (fid, ts) in enumerate(zip(frame_ids, timestamps))
            ]

        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        records: List[FrameCaptionRecord] = []
        with torch.inference_mode():
            for start in range(0, len(frames_rgb), batch_size):
                b_frames = frames_rgb[start : start + batch_size]
                b_ids = frame_ids[start : start + batch_size]
                b_ts = timestamps[start : start + batch_size]
                pil_imgs = [Image.fromarray(f) for f in b_frames]
                inputs = self._processor(images=pil_imgs, return_tensors="pt").to(self.device)
                if self.use_fp16 and "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

                gen_out = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                decoded = self._processor.batch_decode(gen_out.sequences, skip_special_tokens=True)

                # Estimate mean token max-probability as an uncalibrated generation confidence proxy
                step_confs = []
                if gen_out.scores:
                    for step_logits in gen_out.scores:
                        probs = torch.softmax(step_logits.float(), dim=-1)
                        step_confs.append(probs.max(dim=-1).values.cpu().numpy())
                    mean_seq_confs = np.mean(np.stack(step_confs, axis=0), axis=0).tolist()
                else:
                    mean_seq_confs = [0.5] * len(decoded)

                for offset, (fid, ts, text, conf) in enumerate(zip(b_ids, b_ts, decoded, mean_seq_confs)):
                    records.append(
                        FrameCaptionRecord(
                            caption_id=f"cap_{start + offset + 1:04d}",
                            frame_id=int(fid),
                            timestamp_seconds=round(float(ts), 4),
                            caption_text=text.strip(),
                            confidence=round(float(max(0.05, min(0.95, conf))), 4),
                            source_model="Salesforce/blip-image-captioning-base",
                        )
                    )
        return records

    @staticmethod
    def aggregate_event_descriptions(
        event_windows: Sequence[tuple[str, float, float]],
        frame_captions: Sequence[FrameCaptionRecord],
        action_records: Sequence[TemporalActionRecord],
        detections: Sequence[DetectionRecord],
    ) -> List[AggregatedEventCaption]:
        """Combine frame captions, R3D-18 action context, and detected objects per event window."""
        results: List[AggregatedEventCaption] = []
        for ev_id, s, e in event_windows:
            ev_caps = [c for c in frame_captions if s - 0.5 <= c.timestamp_seconds <= e + 0.5]
            dedup = deduplicate_captions([c.caption_text for c in ev_caps])

            ev_acts = [a for a in action_records if a.end_seconds >= s and a.start_seconds <= e]
            top_act = None
            if ev_acts:
                best_act = max(ev_acts, key=lambda a: a.top1_confidence)
                if best_act.top1_confidence >= 0.15:
                    top_act = f"{best_act.top1_action} (R3D-18 conf={best_act.top1_confidence:.2f})"

            ev_objs = sorted(
                {d.class_name for d in detections if s - 0.25 <= d.timestamp_seconds <= e + 0.25}
            )

            parts = []
            if dedup:
                parts.append(f"Visual scene: {'; '.join(dedup[:2])}")
            else:
                parts.append(f"Visual segment [{s:.2f}s-{e:.2f}s]")
            if top_act:
                parts.append(f"Action cue: {top_act}")
            if ev_objs:
                parts.append(f"Detected objects: {', '.join(ev_objs[:6])}")

            mean_conf = (
                sum(c.confidence for c in ev_caps) / len(ev_caps) if ev_caps else 0.30
            )
            models = sorted(
                set(
                    [c.source_model for c in ev_caps]
                    + (["torchvision.r3d_18"] if ev_acts else [])
                    + (["ssdlite320_mobilenet_v3_large_coco"] if ev_objs else [])
                )
            )

            results.append(
                AggregatedEventCaption(
                    event_id=ev_id,
                    start_seconds=round(float(s), 4),
                    end_seconds=round(float(e), 4),
                    frame_captions=ev_caps,
                    deduplicated_captions=dedup,
                    top_action_context=top_act,
                    observed_objects=ev_objs,
                    event_description=" | ".join(parts),
                    confidence=round(float(mean_conf), 4),
                    source_models=models,
                )
            )
        return results
