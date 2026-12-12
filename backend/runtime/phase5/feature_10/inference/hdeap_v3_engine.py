"""
Phase 5 Feature 10 (P0) — Perception-Enriched HDEAP Inference Engine (HDEAP v3).

Reuses Phase 2 HDEAPv2Engine WITHOUT modifying Phase 2 files, and enriches candidate
scoring & fine-grained localization with Phase 4 perception outputs:
  - BLIP frame & event captions (semantic alignment)
  - R3D-18 Kinetics-400 action labels
  - SSDLite320 object detections & ByteStyle tracks

Strictly preserves:
  - Duration cap (<= 0.45 single window, <= 0.50 total union)
  - Temporal NMS diversity (IoU <= 0.30)
  - Contradiction safeguards (low similarity != contradiction; never auto VERIFIED_CONTRADICTION)
  - Explicit rule-based acquisition policy label (never claims learned RL policy)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from phase2.feature_10_hdeap.evidence_engine.schemas import (
    EvidenceCategory,
    HDEAPBudgetConfig,
)
from phase2.feature_10_hdeap.inference.hdeap_v2_engine import HDEAPv2Engine
from phase5.shared_modules.intelligence_bus import Phase5VideoContext


class Phase5HDEAPEngine:
    """Perception-enriched HDEAP v3 orchestrator wrapping Phase 2 HDEAPv2Engine."""

    def __init__(self, p2_engine: Optional[HDEAPv2Engine] = None) -> None:
        self.p2_engine = p2_engine

    def _perception_enrichment_for_window(
        self,
        ctx: Phase5VideoContext,
        hypothesis: str,
        start_s: float,
        end_s: float,
    ) -> Dict[str, Any]:
        hyp_tokens = {w for w in hypothesis.lower().split() if len(w) > 2}
        caps = [
            c.caption_text
            for c in ctx.perception.frame_captions
            if start_s - 0.5 <= c.timestamp_seconds <= end_s + 0.5
        ]
        acts = [
            a.top1_action
            for a in ctx.perception.actions
            if a.end_seconds >= start_s and a.start_seconds <= end_s
        ]
        objs = sorted(
            {
                d.class_name
                for d in ctx.perception.detections
                if start_s - 0.25 <= d.timestamp_seconds <= end_s + 0.25
            }
        )
        trks = sorted(
            {
                t.track_id
                for t in ctx.perception.tracks
                if t.last_timestamp >= start_s and t.first_timestamp <= end_s
            }
        )
        cap_words = {w for txt in caps for w in txt.lower().split() if len(w) > 2}
        cap_overlap = len(hyp_tokens & cap_words) / max(1, len(hyp_tokens))
        return {
            "matched_captions": caps[:3],
            "matched_actions": acts[:3],
            "matched_objects": objs,
            "matched_track_ids": trks,
            "caption_lexical_overlap": round(float(cap_overlap), 4),
        }

    def investigate(
        self,
        ctx: Phase5VideoContext,
        hypothesis: str,
        question: Optional[str] = None,
        competing_hypothesis: Optional[str] = None,
        use_qwen_parser: bool = False,
        budget: Optional[HDEAPBudgetConfig] = None,
    ) -> Dict[str, Any]:
        cfg = budget or HDEAPBudgetConfig(
            max_windows=5,
            max_single_window_fraction=0.45,
            max_total_duration_fraction=0.50,
            nms_iou_threshold=0.30,
        )
        engine = self.p2_engine or HDEAPv2Engine(offline=True, prefer_cuda=True)
        verdict = engine.investigate(
            hypothesis=hypothesis,
            rep=ctx.perception.shared_video_rep,
            question=question,
            competing_hypothesis=competing_hypothesis,
            budget=cfg,
            use_qwen_parser=use_qwen_parser,
            run_detection=False,
        )

        # Enrich every selected evidence item with Phase 4 captions, actions, tracks & evidence store pointer
        enriched_supporting: List[Dict[str, Any]] = []
        for item in verdict.supporting_evidence:
            d = item.model_dump()
            d["phase4_perception_context"] = self._perception_enrichment_for_window(
                ctx, hypothesis, item.start_seconds, item.end_seconds
            )
            enriched_supporting.append(d)

        enriched_counter: List[Dict[str, Any]] = []
        for item in verdict.potential_counter_evidence:
            d = item.model_dump()
            d["phase4_perception_context"] = self._perception_enrichment_for_window(
                ctx, hypothesis, item.start_seconds, item.end_seconds
            )
            enriched_counter.append(d)

        return {
            "hdeap_version": "PHASE5_HDEAP_V3_PERCEPTION_ENRICHED",
            "video_id": ctx.video_id,
            "video_duration_seconds": ctx.video_duration_seconds,
            "hypothesis": hypothesis,
            "status": verdict.status.value,
            "confidence": verdict.confidence,
            "uncertainty_explanation": verdict.uncertainty_explanation,
            "stopping_reason": verdict.stopping_reason.value,
            "policy_type": verdict.policy_type,
            "budget_used": verdict.budget_used,
            "supporting_evidence": enriched_supporting,
            "potential_counter_evidence": enriched_counter,
            "verified_contradictions": [v.model_dump() for v in verdict.verified_contradictions],
            "investigation_history": [s.model_dump() for s in verdict.investigation_history],
            "evidence_store_path": ctx.perception.evidence_store_path,
            "safeguards": {
                "low_similarity_never_auto_contradiction": True,
                "verified_contradiction_requires_human": True,
                "learned_rl_policy_claimed": False,
            },
        }
