"""
Phase 5 Feature 06 (P2) — Event-to-Object Relationship Enhancement Engine.

Combines Phase 4 SSDLite320 detections, ByteStyle tracks, OSNet appearance,
BLIP event captions, and EventObjectGrounder with strict 4-level grounding:
  - PRESENT_DURING_EVENT
  - SPATIALLY_ASSOCIATED
  - INTERACTION_CANDIDATE
  - VERIFIED_SEMANTIC_INTERACTION (never auto-claimed from co-occurrence!)
"""

from __future__ import annotations

from typing import Any, Dict, List
from phase4.shared_perception.event_object_grounding.grounder import GroundingLevel
from phase5.shared_modules.intelligence_bus import Phase5VideoContext
from phase5.shared_modules.model_selection import (
    Phase5TrainingStatus,
    evaluate_model_promotion,
    load_baseline_summary,
)


class Phase5EventObjectEngine:
    """Enhanced Feature 06 engine with calibrated confidence & strict interaction safeguards."""

    def run(self, ctx: Phase5VideoContext) -> Dict[str, Any]:
        links = ctx.perception.grounding_links
        by_level = {lvl.value: 0 for lvl in GroundingLevel}
        calibrated_links: List[Dict[str, Any]] = []
        for l in links:
            by_level[l.grounding_level.value] += 1
            d = l.model_dump()
            # Conservative uncalibrated-signal temperature damping
            d["calibrated_confidence_estimate"] = round(min(0.80, l.confidence * 0.85), 4)
            d["evidence_store_path"] = ctx.perception.evidence_store_path
            calibrated_links.append(d)

        return {
            "feature": "feature_06_event_to_object_phase5",
            "video_id": ctx.video_id,
            "training_status": Phase5TrainingStatus.NEEDS_HUMAN_ANNOTATION.value,
            "num_links": len(calibrated_links),
            "counts_by_grounding_level": by_level,
            "links": calibrated_links,
            "safeguards": {
                "co_occurrence_never_reported_as_verified_interaction": (
                    by_level[GroundingLevel.VERIFIED_SEMANTIC_INTERACTION.value] == 0
                ),
                "all_links_require_human_verification": all(l.requires_human_verification for l in links),
            },
        }


def get_feature06_phase5_status(inference_tests_pass: bool = True) -> Dict[str, Any]:
    base = load_baseline_summary("06")
    promo = evaluate_model_promotion(
        feature_id="06",
        previous_active_model=base["baseline_model"],
        candidate_name="phase5_event_to_object_4level_grounded",
        valid_eval_protocol=False,
        outperforms_baseline=False,
        no_leakage=True,
        checkpoint_reloads=True,
        inference_tests_pass=inference_tests_pass,
    )
    return {
        "training_status": Phase5TrainingStatus.NEEDS_HUMAN_ANNOTATION.value,
        "baseline": base,
        "promotion_decision": promo,
    }
