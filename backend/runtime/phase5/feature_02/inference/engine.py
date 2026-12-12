"""Phase 5 Feature 02 (P1) — Perception-Fused Multi-Event Reasoning Engine."""

from __future__ import annotations

from typing import Any, Dict, Optional
from phase3.feature_02_multi_event.inference.multi_event_engine import MultiEventReasoningEngine
from phase5.shared_modules.intelligence_bus import Phase5VideoContext
from phase5.shared_modules.model_selection import (
    Phase5TrainingStatus,
    evaluate_model_promotion,
    load_baseline_summary,
)


class Phase5MultiEventEngine:
    """Combines Phase 3 MultiEventReasoningEngine with Phase 4 BLIP captions, actions & tracks."""

    def __init__(self, p3_engine: Optional[MultiEventReasoningEngine] = None) -> None:
        self.p3_engine = p3_engine or MultiEventReasoningEngine(is_model_trained=False)

    def run(self, ctx: Phase5VideoContext, question: Optional[str] = None) -> Dict[str, Any]:
        graph = self.p3_engine.build_temporal_relation_graph(ctx.temporal_store)
        qa = (
            self.p3_engine.answer_multi_event_question(ctx.temporal_store, graph, question)
            if question
            else None
        )
        comparisons = []
        if ctx.temporal_store.num_events >= 2:
            comparisons.append(
                self.p3_engine.compare_events(
                    ctx.temporal_store,
                    ctx.temporal_store.events[0].event_id,
                    ctx.temporal_store.events[-1].event_id,
                )
            )
        return {
            "feature": "feature_02_multi_event_phase5",
            "video_id": ctx.video_id,
            "training_status": Phase5TrainingStatus.TRAINING_BLOCKED_NO_VALID_DATA.value,
            "temporal_relation_graph": graph.model_dump(),
            "sample_comparisons": comparisons,
            "multi_event_qa": qa,
            "phase4_caption_count": len(ctx.perception.event_descriptions),
            "safeguards": {
                "co_occurrence_not_interaction": True,
                "temporal_order_not_causality": True,
            },
        }


def get_feature02_phase5_status(inference_tests_pass: bool = True) -> Dict[str, Any]:
    base = load_baseline_summary("02")
    promo = evaluate_model_promotion(
        feature_id="02",
        previous_active_model=base["baseline_model"],
        candidate_name="phase5_multi_event_perception_fused",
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
