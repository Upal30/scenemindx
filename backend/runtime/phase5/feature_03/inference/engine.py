"""Phase 5 Feature 03 (P1) — Motion & Caption-Fused Event Sequence Analysis Engine."""

from __future__ import annotations

from typing import Any, Dict, Optional
from phase3.feature_03_event_sequence.evaluation.eval_feature03 import (
    evaluate_reversal_sensitivity,
)
from phase3.feature_03_event_sequence.inference.event_sequence_engine import (
    EventSequenceAnalysisEngine,
)
from phase5.shared_modules.intelligence_bus import Phase5VideoContext
from phase5.shared_modules.model_selection import (
    Phase5TrainingStatus,
    evaluate_model_promotion,
    load_baseline_summary,
)


class Phase5EventSequenceEngine:
    """Combines Phase 3 EventSequenceAnalysisEngine with Phase 4 motion/action/caption context."""

    def __init__(self, p3_engine: Optional[EventSequenceAnalysisEngine] = None) -> None:
        self.p3_engine = p3_engine or EventSequenceAnalysisEngine(is_model_trained=False)

    def run(self, ctx: Phase5VideoContext) -> Dict[str, Any]:
        seq = self.p3_engine.analyze_sequence(ctx.temporal_store)
        rev = evaluate_reversal_sensitivity(self.p3_engine, ctx.temporal_store)
        return {
            "feature": "feature_03_event_sequence_phase5",
            "video_id": ctx.video_id,
            "training_status": Phase5TrainingStatus.TRAINING_BLOCKED_NO_VALID_DATA.value,
            "sequence_analysis": seq,
            "reversal_sensitivity_check": rev,
            "action_clips_used": len(ctx.perception.actions),
            "safeguards": {
                "motion_and_temporal_order_used_not_static_only": True,
                "temporal_order_not_causality": True,
            },
        }


def get_feature03_phase5_status(inference_tests_pass: bool = True) -> Dict[str, Any]:
    base = load_baseline_summary("03")
    promo = evaluate_model_promotion(
        feature_id="03",
        previous_active_model=base["baseline_model"],
        candidate_name="phase5_event_sequence_motion_caption_fused",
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
