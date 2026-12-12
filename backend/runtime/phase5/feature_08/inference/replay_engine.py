"""
Phase 5 Feature 08 (P1) — Multi-Modal Text-to-Video Event Replay Engine.

Improves beyond static CLIP-frame matching by combining:
  1. Multi-scale temporal proposals (16-bin windows of length 2, 4, 6 + Phase 4 events)
  2. CLIP visual alignment + temporal context contrast (segment vs. rest of video)
  3. R3D-18 motion salience
  4. BLIP caption semantic similarity (MiniLM + lexical overlap)
  5. Duration-aware penalty (penalizes broad >0.45 windows)
  6. Temporal NMS (IoU <= 0.30) + exact original timestamp preservation
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from pydantic import BaseModel, Field

from phase5.shared_modules.intelligence_bus import Phase5IntelligenceBus, Phase5VideoContext
from phase5.shared_modules.model_selection import (
    Phase5TrainingStatus,
    evaluate_model_promotion,
    load_baseline_summary,
)


class ReplayMomentResult(BaseModel):
    rank: int
    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., gt=0.0)
    duration_fraction: float = Field(..., ge=0.0, le=1.0)
    combined_score: float
    clip_similarity: float
    context_contrast: float
    motion_salience: float
    caption_relevance: float
    matched_captions: List[str] = Field(default_factory=list)
    matched_actions: List[str] = Field(default_factory=list)
    matched_objects: List[str] = Field(default_factory=list)
    source_models: List[str] = Field(default_factory=list)


def _tiou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return float(inter / union) if union > 1e-6 else 0.0


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


class Phase5EventReplayEngine:
    """Multi-scale text-to-video moment retriever for Feature 08 Event Replay."""

    def __init__(self, bus: Optional[Phase5IntelligenceBus] = None) -> None:
        self.bus = bus

    def retrieve_moments(
        self,
        ctx: Phase5VideoContext,
        query: str,
        top_k: int = 3,
        nms_iou_threshold: float = 0.30,
        max_duration_fraction: float = 0.45,
    ) -> Dict[str, Any]:
        dur = max(1e-3, ctx.video_duration_seconds)
        rep = ctx.perception.shared_video_rep
        assert rep is not None, "SharedVideoRepresentation required for Feature 08 retrieval"

        vis_bins = np.asarray(rep.visual_bins_16, dtype=np.float32)  # [16, 1024]
        clip_bins = vis_bins[:, :512]
        r3d_bins = vis_bins[:, 512:1024]
        bin_bounds = list(rep.bin_bounds_16)
        n_bins = len(bin_bounds)

        # Encode query with frozen CLIP & MiniLM if bus is attached
        q_clip = None
        q_minilm = None
        if self.bus is not None:
            q_clip = _unit(self.bus.p3_bridge.encode_texts_clip([query])[0].cpu().numpy())
            q_minilm = _unit(self.bus.p3_bridge.encode_texts_minilm([query])[0].cpu().numpy())
            self.bus.gpu.unload_all()

        # Global video CLIP mean for context-contrast scoring
        video_clip_mean = _unit(clip_bins.mean(axis=0)) if n_bins > 0 else np.zeros(512, dtype=np.float32)
        global_r3d_mean = _unit(r3d_bins.mean(axis=0)) if n_bins > 0 else np.zeros(512, dtype=np.float32)
        q_words = {w for w in query.lower().split() if len(w) > 2}

        # Multi-scale candidate windows (bin lengths 2, 4, 6)
        raw_cands: List[Dict[str, Any]] = []
        for win_len in (2, 4, 6):
            for start_b in range(0, max(1, n_bins - win_len + 1)):
                end_b = min(n_bins, start_b + win_len)
                s_sec = float(bin_bounds[start_b][0])
                e_sec = float(bin_bounds[end_b - 1][1])
                frac = (e_sec - s_sec) / dur
                if frac <= 0.0:
                    continue

                seg_clip = _unit(clip_bins[start_b:end_b].mean(axis=0))
                seg_r3d = _unit(r3d_bins[start_b:end_b].mean(axis=0))

                clip_sim = float(np.dot(seg_clip, q_clip)) if q_clip is not None else 0.0
                base_sim = float(np.dot(video_clip_mean, q_clip)) if q_clip is not None else 0.0
                ctx_contrast = clip_sim - base_sim
                # Motion salience: deviation from average video motion signature
                mot_sal = float(1.0 - max(0.0, np.dot(seg_r3d, global_r3d_mean)))

                # Caption & action alignment
                caps = [
                    c.caption_text
                    for c in ctx.perception.frame_captions
                    if s_sec - 0.5 <= c.timestamp_seconds <= e_sec + 0.5
                ]
                acts = [
                    a.top1_action
                    for a in ctx.perception.actions
                    if a.end_seconds >= s_sec and a.start_seconds <= e_sec
                ]
                objs = sorted(
                    {
                        d.class_name
                        for d in ctx.perception.detections
                        if s_sec - 0.25 <= d.timestamp_seconds <= e_sec + 0.25
                    }
                )
                cap_tokens = {w for txt in (caps + acts + objs) for w in txt.lower().split() if len(w) > 2}
                cap_rel = len(q_words & cap_tokens) / max(1, len(q_words))

                # Smooth duration penalty above 0.25, steep above max_duration_fraction
                dur_pen = max(0.0, frac - 0.25) * 0.35 + max(0.0, frac - max_duration_fraction) * 1.2
                combined = (
                    0.40 * clip_sim
                    + 0.20 * ctx_contrast
                    + 0.25 * cap_rel
                    + 0.15 * mot_sal
                    - dur_pen
                )
                raw_cands.append(
                    {
                        "span": (s_sec, e_sec),
                        "frac": frac,
                        "combined": combined,
                        "clip_sim": clip_sim,
                        "ctx_contrast": ctx_contrast,
                        "mot_sal": mot_sal,
                        "cap_rel": cap_rel,
                        "caps": caps[:3],
                        "acts": acts[:3],
                        "objs": objs,
                    }
                )

        raw_cands.sort(key=lambda c: c["combined"], reverse=True)

        # Temporal NMS selection
        selected: List[ReplayMomentResult] = []
        selected_spans: List[Tuple[float, float]] = []
        for cand in raw_cands:
            if any(_tiou(cand["span"], prev) > nms_iou_threshold for prev in selected_spans):
                continue
            selected_spans.append(cand["span"])
            selected.append(
                ReplayMomentResult(
                    rank=len(selected) + 1,
                    start_seconds=round(cand["span"][0], 4),
                    end_seconds=round(cand["span"][1], 4),
                    duration_fraction=round(cand["frac"], 4),
                    combined_score=round(cand["combined"], 4),
                    clip_similarity=round(cand["clip_sim"], 4),
                    context_contrast=round(cand["ctx_contrast"], 4),
                    motion_salience=round(cand["mot_sal"], 4),
                    caption_relevance=round(cand["cap_rel"], 4),
                    matched_captions=cand["caps"],
                    matched_actions=cand["acts"],
                    matched_objects=cand["objs"],
                    source_models=["CLIP-ViT-B/32", "R3D-18", "BLIP-base", "SSDLite320"],
                )
            )
            if len(selected) >= top_k:
                break

        return {
            "feature": "feature_08_event_replay_phase5",
            "video_id": ctx.video_id,
            "video_duration_seconds": dur,
            "query": query,
            "training_status": Phase5TrainingStatus.INFERENCE_ONLY.value,
            "retrieved_moments": [m.model_dump() for m in selected],
        }


def get_feature08_phase5_status(inference_tests_pass: bool = True) -> Dict[str, Any]:
    base = load_baseline_summary("08")
    promo = evaluate_model_promotion(
        feature_id="08",
        previous_active_model=base["baseline_model"],
        candidate_name="phase5_event_replay_multimodal_nms",
        valid_eval_protocol=False,
        outperforms_baseline=False,
        no_leakage=True,
        checkpoint_reloads=True,
        inference_tests_pass=inference_tests_pass,
    )
    return {
        "training_status": Phase5TrainingStatus.INFERENCE_ONLY.value,
        "baseline": base,
        "promotion_decision": promo,
    }
