"""
Phase 5 Feature 01 (P2) — Automatic Event Timeline Engine.

Generates chronological event proposals using multimodal change-point scoring
on CLIP + R3D-18 temporal bins, handles overlapping events via Temporal NMS,
and attaches Phase 4 BLIP captions & R3D-18 action cues.

Honest disclaimer: precise boundary localization requires real ground-truth
event boundary annotations for supervised fine-tuning.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
from pydantic import BaseModel, Field

from phase5.shared_modules.intelligence_bus import Phase5VideoContext
from phase5.shared_modules.model_selection import (
    Phase5TrainingStatus,
    evaluate_model_promotion,
    load_baseline_summary,
)


class TimelineEventProposal(BaseModel):
    event_id: str
    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., gt=0.0)
    boundary_score: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    description: str
    top_action: str = "unclassified"
    observed_objects: List[str] = Field(default_factory=list)
    source_models: List[str] = Field(default_factory=list)


def _tiou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return float(inter / union) if union > 1e-6 else 0.0


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


class Phase5EventTimelineEngine:
    """Change-point + multi-scale Temporal NMS timeline localizer for Feature 01."""

    def build_timeline(
        self,
        ctx: Phase5VideoContext,
        nms_iou_threshold: float = 0.50,
        max_events: int = 6,
    ) -> Dict[str, Any]:
        rep = ctx.perception.shared_video_rep
        assert rep is not None
        dur = max(1e-3, ctx.video_duration_seconds)
        vis_bins = np.asarray(rep.visual_bins_16, dtype=np.float32)  # [16, 1024]
        bounds = list(rep.bin_bounds_16)
        n = len(bounds)

        # Compute adjacent bin multimodal change-point novelty (CLIP + R3D-18)
        novelty = np.zeros(n, dtype=np.float32)
        for i in range(1, n):
            c_sim = float(np.dot(_unit(vis_bins[i, :512]), _unit(vis_bins[i - 1, :512])))
            r_sim = float(np.dot(_unit(vis_bins[i, 512:]), _unit(vis_bins[i - 1, 512:])))
            novelty[i] = max(0.0, 1.0 - 0.5 * (c_sim + r_sim))

        # Select top change-point split indices + video start/end
        split_candidates = sorted(range(2, n - 1), key=lambda k: float(novelty[k]), reverse=True)
        splits = sorted({0, n} | set(split_candidates[:3]))

        raw_props: List[Tuple[float, float, float]] = []
        for a, b in zip(splits, splits[1:]):
            if b <= a:
                continue
            s_sec = float(bounds[a][0])
            e_sec = float(bounds[b - 1][1])
            b_sc = float(min(0.95, 0.45 + 0.5 * max(novelty[a], novelty[b - 1])))
            raw_props.append((s_sec, e_sec, b_sc))

        # Also add overlapping mid-scale proposals around strongest novelty peak
        if split_candidates:
            pk = split_candidates[0]
            s_ov = float(bounds[max(0, pk - 2)][0])
            e_ov = float(bounds[min(n - 1, pk + 1)][1])
            raw_props.append((s_ov, e_ov, float(min(0.90, 0.40 + 0.5 * novelty[pk]))))

        # Temporal NMS
        raw_props.sort(key=lambda x: x[2], reverse=True)
        kept: List[Tuple[float, float, float]] = []
        for s, e, sc in raw_props:
            if any(_tiou((s, e), (ks, ke)) > nms_iou_threshold for ks, ke, _ in kept):
                continue
            kept.append((s, e, sc))
            if len(kept) >= max_events:
                break

        # Sort chronologically
        kept.sort(key=lambda x: (x[0], x[1]))

        timeline: List[TimelineEventProposal] = []
        for idx, (s, e, sc) in enumerate(kept, start=1):
            caps = [
                c.caption_text
                for c in ctx.perception.frame_captions
                if s - 0.5 <= c.timestamp_seconds <= e + 0.5
            ]
            acts = [
                a for a in ctx.perception.actions if a.end_seconds >= s and a.start_seconds <= e
            ]
            objs = sorted(
                {
                    d.class_name
                    for d in ctx.perception.detections
                    if s - 0.25 <= d.timestamp_seconds <= e + 0.25
                }
            )
            top_act = max(acts, key=lambda a: a.top1_confidence).top1_action if acts else "unclassified"
            desc = caps[0] if caps else f"Detected temporal event [{s:.2f}s-{e:.2f}s] ({top_act})"
            timeline.append(
                TimelineEventProposal(
                    event_id=f"tl_evt_{idx:03d}",
                    start_seconds=round(s, 4),
                    end_seconds=round(e, 4),
                    boundary_score=round(sc, 4),
                    confidence=round(min(0.85, sc * 0.9), 4),
                    description=desc,
                    top_action=top_act,
                    observed_objects=objs,
                    source_models=["CLIP-ViT-B/32", "R3D-18", "BLIP-base", "SSDLite320"],
                )
            )

        return {
            "feature": "feature_01_automatic_event_timeline_phase5",
            "video_id": ctx.video_id,
            "video_duration_seconds": dur,
            "training_status": Phase5TrainingStatus.TRAINING_BLOCKED_NO_VALID_DATA.value,
            "num_events": len(timeline),
            "timeline": [t.model_dump() for t in timeline],
            "localization_disclaimer": (
                "Unsupervised multimodal change-point boundaries; precise boundary calibration "
                "requires real ground-truth event timestamp annotations."
            ),
        }


def get_feature01_phase5_status(inference_tests_pass: bool = True) -> Dict[str, Any]:
    base = load_baseline_summary("01")
    promo = evaluate_model_promotion(
        feature_id="01",
        previous_active_model=base["baseline_model"],
        candidate_name="phase5_event_timeline_changepoint_nms",
        valid_eval_protocol=False,
        outperforms_baseline=False,
        no_leakage=True,
        checkpoint_reloads=True,
        inference_tests_pass=inference_tests_pass,
    )
    return {
        "training_status": Phase5TrainingStatus.TRAINING_BLOCKED_NO_VALID_DATA.value,
        "baseline": base,
        "promotion_decision": promo,
    }
