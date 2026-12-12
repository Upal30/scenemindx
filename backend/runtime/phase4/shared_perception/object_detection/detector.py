"""
Phase 4 Advanced Object Detection (SSDLite320 MobileNetV3-Large COCO).

Implements:
  1. Person, Vehicle, and Common Object detection strictly within COCO_V1 classes
  2. Bounding box extraction with original image dimensions preserved
  3. Object class confidence & timestamp association
  4. Confidence filtering & class-aware duplicate detection suppression (NMS)
  5. Strict Pydantic v2 DetectionRecord schema (Detection ID, Frame ID, Timestamp,
     Class Name, Super-Category, Confidence, BBox, Image Size, Source Model)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np
from pydantic import BaseModel, Field
import torch
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

COCO_CATEGORIES: List[str] = list(
    SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.meta.get("categories", [])
)
VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"}
PERSON_CLASSES = {"person"}


def classify_super_category(class_name: str) -> str:
    low = class_name.lower()
    if low in PERSON_CLASSES:
        return "person"
    if low in VEHICLE_CLASSES:
        return "vehicle"
    return "common_object"


class DetectionRecord(BaseModel):
    """Single object detection with traceable frame, timestamp, and original dimensions."""

    detection_id: str = Field(default_factory=lambda: f"det_{uuid.uuid4().hex[:10]}")
    frame_id: int = Field(..., ge=0)
    timestamp_seconds: float = Field(..., ge=0.0)
    class_name: str
    super_category: str = "common_object"  # person | vehicle | common_object
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in original pixels
    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    source_model: str = "ssdlite320_mobilenet_v3_large_coco"


def box_iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-6 else 0.0


def suppress_duplicate_detections(
    detections: Sequence[DetectionRecord],
    iou_threshold: float = 0.50,
) -> List[DetectionRecord]:
    """Class-aware Non-Maximum Suppression to remove duplicate overlapping boxes."""
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[DetectionRecord] = []
    for cand in ordered:
        duplicate = False
        for prev in kept:
            if (
                prev.frame_id == cand.frame_id
                and prev.class_name == cand.class_name
                and box_iou_xyxy(prev.bbox_xyxy, cand.bbox_xyxy) >= iou_threshold
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


class AdvancedObjectDetector:
    """Lazy-loading SSDLite320 MobileNetV3 COCO detector with 8 GB VRAM discipline."""

    def __init__(
        self,
        device: str = "cuda",
        confidence_threshold: float = 0.35,
        nms_iou_threshold: float = 0.50,
        allowed_classes: Optional[Sequence[str]] = None,
    ) -> None:
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.confidence_threshold = confidence_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.allowed_classes = set(allowed_classes) if allowed_classes else None
        self._model: Optional[torch.nn.Module] = None

    @property
    def supported_classes(self) -> List[str]:
        return [c for c in COCO_CATEGORIES if c and c not in {"__background__", "N/A"}]

    def _ensure_loaded(self) -> torch.nn.Module:
        if self._model is None:
            weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
            model = ssdlite320_mobilenet_v3_large(weights=weights)
            model.eval().to(self.device)
            self._model = model
        return self._model

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def detect_frames(
        self,
        frames_rgb: Sequence[np.ndarray],
        frame_ids: Sequence[int],
        timestamps: Sequence[float],
        batch_size: int = 8,
    ) -> List[DetectionRecord]:
        """Run SSDLite320 inference on RGB uint8 HxWx3 frames, preserving original pixel coords."""
        if not frames_rgb:
            return []
        model = self._ensure_loaded()
        all_records: List[DetectionRecord] = []

        with torch.inference_mode():
            for start in range(0, len(frames_rgb), batch_size):
                batch_frames = frames_rgb[start : start + batch_size]
                batch_ids = frame_ids[start : start + batch_size]
                batch_ts = timestamps[start : start + batch_size]

                tensors = [
                    torch.from_numpy(f).permute(2, 0, 1).float().div(255.0).to(self.device)
                    for f in batch_frames
                ]
                outputs = model(tensors)

                for frame_np, fid, ts, out in zip(batch_frames, batch_ids, batch_ts, outputs):
                    h, w = int(frame_np.shape[0]), int(frame_np.shape[1])
                    boxes = out["boxes"].detach().cpu().numpy()
                    labels = out["labels"].detach().cpu().numpy()
                    scores = out["scores"].detach().cpu().numpy()

                    frame_dets: List[DetectionRecord] = []
                    for box, lbl, sc in zip(boxes, labels, scores):
                        conf = float(sc)
                        if conf < self.confidence_threshold:
                            continue
                        lbl_idx = int(lbl)
                        if lbl_idx <= 0 or lbl_idx >= len(COCO_CATEGORIES):
                            continue
                        cls_name = COCO_CATEGORIES[lbl_idx]
                        if cls_name in {"__background__", "N/A"}:
                            continue
                        if self.allowed_classes is not None and cls_name not in self.allowed_classes:
                            continue
                        x1 = max(0.0, min(float(w), float(box[0])))
                        y1 = max(0.0, min(float(h), float(box[1])))
                        x2 = max(x1 + 1e-3, min(float(w), float(box[2])))
                        y2 = max(y1 + 1e-3, min(float(h), float(box[3])))
                        frame_dets.append(
                            DetectionRecord(
                                frame_id=int(fid),
                                timestamp_seconds=round(float(ts), 4),
                                class_name=cls_name,
                                super_category=classify_super_category(cls_name),
                                confidence=round(conf, 4),
                                bbox_xyxy=(round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)),
                                image_width=w,
                                image_height=h,
                            )
                        )
                    all_records.extend(
                        suppress_duplicate_detections(frame_dets, iou_threshold=self.nms_iou_threshold)
                    )
        return all_records

    def summarize_detections(self, detections: Sequence[DetectionRecord]) -> Dict[str, object]:
        counts: Dict[str, int] = {}
        super_counts = {"person": 0, "vehicle": 0, "common_object": 0}
        for d in detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
            super_counts[d.super_category] = super_counts.get(d.super_category, 0) + 1
        return {
            "total_detections": len(detections),
            "by_super_category": super_counts,
            "by_class": counts,
            "source_model": "ssdlite320_mobilenet_v3_large_coco",
        }
