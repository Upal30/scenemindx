"""Modules D & E — Supporting Evidence Analysis & Contradictory Evidence Safeguards.

STRICT EPISTEMOLOGICAL RULES:
1. Low visual similarity is NOT contradictory evidence (classified as IRRELEVANT or INSUFFICIENT).
2. Five explicit evidence categories:
   - SUPPORTING
   - POTENTIAL_COUNTER_EVIDENCE
   - VERIFIED_CONTRADICTION
   - IRRELEVANT
   - INSUFFICIENT
3. POTENTIAL_COUNTER_EVIDENCE requires concrete conflicting visual alignment (a specific
   conflicting observation / competing hypothesis scoring both >= 0.24 CLIP similarity AND
   >= +0.04 higher than the target hypothesis on the same window).
4. VERIFIED_CONTRADICTION is NEVER fabricated automatically from pretrained similarity
   scores — it requires explicit human verification.
"""
from __future__ import annotations

from typing import List

from phase2.feature_10_hdeap.evidence_engine.schemas import (
    AnalyzedEvidenceItem,
    EvidenceCategory,
    RankedEvidenceCandidate,
    StructuredHypothesis,
)


class EvidenceAnalyzer:
    """Modules D & E: Categorizes ranked candidates into supporting, potential counter-evidence, irrelevant, or insufficient."""

    def __init__(
        self,
        support_vis_threshold: float = 0.20,
        support_score_threshold: float = 0.25,
        conflict_vis_threshold: float = 0.24,
        conflict_margin_threshold: float = 0.04,
        irrelevant_vis_threshold: float = 0.14,
    ) -> None:
        self.support_vis_threshold = support_vis_threshold
        self.support_score_threshold = support_score_threshold
        self.conflict_vis_threshold = conflict_vis_threshold
        self.conflict_margin_threshold = conflict_margin_threshold
        self.irrelevant_vis_threshold = irrelevant_vis_threshold

    def analyze_candidate(
        self,
        cand: RankedEvidenceCandidate,
        structured_hyp: StructuredHypothesis,
        evidence_id: str,
    ) -> AnalyzedEvidenceItem:
        vis = cand.visual_similarity
        exp_vis = cand.expected_evidence_similarity
        conf_vis = cand.conflicting_visual_similarity
        best_pos_vis = max(vis, exp_vis)
        conflict_margin = conf_vis - best_pos_vis

        supporting_obs: List[str] = []
        conflicting_obs: List[str] = []

        # Check object matches against parsed actor / target object
        actor = (structured_hyp.main_actor or "").lower()
        target_obj = (structured_hyp.target_object or "").lower()
        for obj_lab in cand.detected_objects:
            ol = obj_lab.lower()
            if actor and (actor in ol or ol in actor):
                supporting_obs.append(f"Detected expected actor-related object: '{obj_lab}'")
            if target_obj and (target_obj in ol or ol in target_obj):
                supporting_obs.append(f"Detected expected target object: '{obj_lab}'")

        if cand.temporal_context_contrast > 0.02:
            supporting_obs.append(
                f"Positive temporal context contrast (+{cand.temporal_context_contrast:.3f} vs rest of video)"
            )
        if cand.motion_consistency >= 0.55:
            supporting_obs.append(f"Coherent motion signature (R3D consistency={cand.motion_consistency:.3f})")

        # Category adjudication (strict safeguard: low similarity != contradiction!)
        if (
            cand.matched_conflict_text
            and conf_vis >= self.conflict_vis_threshold
            and conflict_margin >= self.conflict_margin_threshold
        ):
            category = EvidenceCategory.POTENTIAL_COUNTER_EVIDENCE
            conflicting_obs.append(
                f"Conflicting observation '{cand.matched_conflict_text}' aligned higher "
                f"(CLIP={conf_vis:.3f}, margin=+{conflict_margin:.3f} over hypothesis)."
            )
            confidence = round(float(min(0.70, max(0.20, conflict_margin * 4.0 + 0.25))), 4)
            rationale = (
                "Potential counter-evidence: an explicitly conflicting observation aligned notably higher "
                "than the hypothesis on this segment. Requires human verification before marking as a verified contradiction."
            )
        elif best_pos_vis >= self.support_vis_threshold and cand.final_rank_score >= self.support_score_threshold:
            category = EvidenceCategory.SUPPORTING
            supporting_obs.insert(
                0,
                f"Hypothesis visual alignment CLIP={vis:.3f} (expected-criteria max={exp_vis:.3f}).",
            )
            confidence = round(
                float(max(0.15, min(0.85, (1.0 - cand.uncertainty) * 0.65 + max(0.0, cand.final_rank_score) * 0.35))),
                4,
            )
            rationale = (
                "Candidate supporting segment consistent with hypothesis visual/motion/object criteria; "
                "uncalibrated pretrained signal, human review recommended."
            )
        elif best_pos_vis < self.irrelevant_vis_threshold:
            category = EvidenceCategory.IRRELEVANT
            confidence = round(float(max(0.05, min(0.50, 1.0 - best_pos_vis))), 4)
            rationale = (
                f"Low visual similarity (CLIP={best_pos_vis:.3f}) indicates an irrelevant or off-topic segment, "
                "NOT contradictory evidence."
            )
        else:
            category = EvidenceCategory.INSUFFICIENT
            confidence = round(float(max(0.10, min(0.45, 1.0 - cand.uncertainty))), 4)
            rationale = (
                f"Ambiguous or weak evidence (CLIP={best_pos_vis:.3f}, rank_score={cand.final_rank_score:.3f}); "
                "insufficient to support or contradict the hypothesis."
            )

        return AnalyzedEvidenceItem(
            evidence_id=evidence_id,
            candidate_id=cand.candidate_id,
            category=category,
            start_seconds=cand.start_seconds,
            end_seconds=cand.end_seconds,
            duration_fraction=cand.duration_fraction,
            confidence=confidence,
            visual_similarity=cand.visual_similarity,
            motion_consistency=cand.motion_consistency,
            uncertainty=cand.uncertainty,
            relevant_objects=list(cand.detected_objects),
            supporting_observations=supporting_obs,
            conflicting_observations_matched=conflicting_obs,
            model_provenance=list(cand.model_provenance),
            requires_human_verification=True,
            rationale=rationale,
        )
