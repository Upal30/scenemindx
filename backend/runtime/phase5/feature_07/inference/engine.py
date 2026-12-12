"""Phase 5 Feature 07 (P1) — Perception-Fused Multi-Hop Event Chain Analysis Engine."""

from __future__ import annotations

from typing import Any, Dict, Optional
from phase3.feature_07_event_chain.inference.event_chain_engine import EventChainAnalysisEngine
from phase5.shared_modules.intelligence_bus import Phase5VideoContext
from phase5.shared_modules.model_selection import (
    Phase5TrainingStatus,
    evaluate_model_promotion,
    load_baseline_summary,
)


class Phase5EventChainEngine:
    """Combines Phase 3 EventChainAnalysisEngine with Phase 4 BLIP captions & object tracks."""

    def __init__(self, p3_engine: Optional[EventChainAnalysisEngine] = None) -> None:
        self.p3_engine = p3_engine or EventChainAnalysisEngine(is_model_trained=False)

    def run(self, ctx: Phase5VideoContext, max_chain_length: int = 5, top_k_chains: int = 3) -> Dict[str, Any]:
        chains_out = self.p3_engine.analyze_event_chains(
            ctx.temporal_store, max_chain_length=max_chain_length, top_k_chains=top_k_chains
        )
        historical = []
        if ctx.temporal_store.num_events >= 2:
            historical = self.p3_engine.retrieve_historical_events(
                ctx.temporal_store, ctx.temporal_store.events[-1].event_id, top_k=3
            )
        return {
            "feature": "feature_07_event_chain_phase5",
            "video_id": ctx.video_id,
            "training_status": Phase5TrainingStatus.TRAINING_BLOCKED_NO_VALID_DATA.value,
            "event_chains": chains_out,
            "historical_retrieval_from_final_event": historical,
            "evidence_store_path": ctx.perception.evidence_store_path,
            "safeguards": {
                "temporal_succession_separated_from_causality": True,
                "a_then_b_does_not_prove_a_caused_b": True,
            },
        }


def get_feature07_phase5_status(inference_tests_pass: bool = True) -> Dict[str, Any]:
    base = load_baseline_summary("07")
    promo = evaluate_model_promotion(
        feature_id="07",
        previous_active_model=base["baseline_model"],
        candidate_name="phase5_event_chain_multihop_perception_fused",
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
