"""Modules F, G & H — Sequential Evidence Acquisition, Conservative Stopping Policy & Final Verification.

- Module F: Iterative acquisition loop identifying missing criteria, selecting next
  informative diverse window within budget (default max 5 windows, <= 50% total duration).
- Module G: Explicit rule-based stopping policy (clearly labeled rule_based_acquisition_policy_v1,
  NOT a learned RL policy).
- Module H: Conservative final hypothesis verdict (SUPPORTED / CONTRADICTED / INSUFFICIENT_EVIDENCE /
  UNVERIFIED) that never issues a confident verdict from similarity scores alone.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from inference.feature_math import iou
from phase2.feature_10_hdeap.evidence_engine.evidence_analyzer import EvidenceAnalyzer
from phase2.feature_10_hdeap.evidence_engine.ranking_engine import union_duration_fraction
from phase2.feature_10_hdeap.evidence_engine.schemas import (
    AcquisitionStep,
    AnalyzedEvidenceItem,
    EvidenceCategory,
    HDEAPBudgetConfig,
    HDEAPVerdict,
    RankedEvidenceCandidate,
    StoppingReason,
    StructuredHypothesis,
)
from shared_engine.schemas import HypothesisStatus


class SequentialAcquisitionEngine:
    """Modules F, G, H: Rule-based iterative evidence acquisition, stopping, and verification."""

    def __init__(self, analyzer: Optional[EvidenceAnalyzer] = None) -> None:
        self.analyzer = analyzer or EvidenceAnalyzer()

    @staticmethod
    def _identify_missing_info(
        structured_hyp: StructuredHypothesis,
        collected: List[AnalyzedEvidenceItem],
    ) -> List[str]:
        missing: List[str] = []
        observed_objs = {o.lower() for item in collected for o in item.relevant_objects}
        if structured_hyp.main_actor:
            a = structured_hyp.main_actor.lower()
            if not any(a in o or o in a for o in observed_objs):
                missing.append(f"actor_not_yet_detected:{structured_hyp.main_actor}")
        if structured_hyp.target_object:
            t = structured_hyp.target_object.lower()
            if not any(t in o or o in t for o in observed_objs):
                missing.append(f"target_object_not_yet_detected:{structured_hyp.target_object}")
        if not any(it.category == EvidenceCategory.SUPPORTING for it in collected):
            missing.append("no_supporting_segment_confirmed_yet")
        if structured_hyp.conflicting_observations and not any(
            it.category in (EvidenceCategory.POTENTIAL_COUNTER_EVIDENCE, EvidenceCategory.VERIFIED_CONTRADICTION)
            for it in collected
        ):
            missing.append("conflicting_observations_not_yet_falsified")
        if structured_hyp.temporal_conditions and len(collected) < 2:
            missing.append(f"temporal_condition_needs_multi_segment_check:{','.join(structured_hyp.temporal_conditions)}")
        return missing

    @staticmethod
    def _information_gain_bonus(
        cand: RankedEvidenceCandidate,
        missing: List[str],
        selected_intervals: List[Tuple[float, float]],
    ) -> Tuple[float, str]:
        bonus = 0.0
        reasons: List[str] = []
        det_lower = [d.lower() for d in cand.detected_objects]

        for m in missing:
            if m.startswith("actor_not_yet_detected:"):
                actor = m.split(":", 1)[1].lower()
                if any(actor in d or d in actor for d in det_lower):
                    bonus += 0.14
                    reasons.append(f"covers missing actor '{actor}'")
            elif m.startswith("target_object_not_yet_detected:"):
                obj = m.split(":", 1)[1].lower()
                if any(obj in d or d in obj for d in det_lower):
                    bonus += 0.14
                    reasons.append(f"covers missing object '{obj}'")
            elif m == "conflicting_observations_not_yet_falsified":
                if cand.conflicting_visual_similarity >= 0.24 and (
                    cand.conflicting_visual_similarity - cand.visual_similarity
                ) >= 0.04:
                    bonus += 0.12
                    reasons.append("probes potential conflicting observation")

        if selected_intervals:
            max_ov = max(iou((cand.norm_start, cand.norm_end), iv) for iv in selected_intervals)
            bonus += 0.08 * (1.0 - max_ov)
            reasons.append(f"temporal diversity (max_iou={max_ov:.2f})")
        else:
            reasons.append("highest-ranked initial evidence candidate")

        return bonus, "; ".join(reasons)

    def acquire_and_verify(
        self,
        video_id: str,
        video_duration_seconds: float,
        structured_hyp: StructuredHypothesis,
        ranked_candidates: List[RankedEvidenceCandidate],
        budget: Optional[HDEAPBudgetConfig] = None,
        human_verified_contradictions: Optional[List[AnalyzedEvidenceItem]] = None,
        human_verified_support: Optional[List[AnalyzedEvidenceItem]] = None,
        vram_summary: Optional[Dict[str, Any]] = None,
    ) -> HDEAPVerdict:
        cfg = budget or HDEAPBudgetConfig()
        pool_cands = [r for r in ranked_candidates if r.passes_duration_cap] or list(ranked_candidates)

        collected: List[AnalyzedEvidenceItem] = []
        selected_ids = set()
        selected_intervals: List[Tuple[float, float]] = []
        history: List[AcquisitionStep] = []
        final_stop = StoppingReason.BUDGET_EXHAUSTED

        # Inject any externally provided human-verified items (never fabricated)
        verified_contradictions: List[AnalyzedEvidenceItem] = list(human_verified_contradictions or [])
        verified_support_items: List[AnalyzedEvidenceItem] = list(human_verified_support or [])

        # Immediate stop if human-verified contradiction already exists
        if verified_contradictions:
            final_stop = StoppingReason.VERIFIED_CONTRADICTION
            history.append(
                AcquisitionStep(
                    step_index=1,
                    missing_information=[],
                    information_gain_reason="Human-verified contradictory evidence already present.",
                    cumulative_duration_fraction=0.0,
                    remaining_duration_budget=cfg.max_total_duration_fraction,
                    stop_decision=StoppingReason.VERIFIED_CONTRADICTION,
                )
            )
        else:
            for step_idx in range(1, cfg.max_windows + 1):
                missing = self._identify_missing_info(structured_hyp, collected)

                best_cand: Optional[RankedEvidenceCandidate] = None
                best_gain_score = -1e9
                best_reason = ""

                for cand in pool_cands:
                    if cand.candidate_id in selected_ids:
                        continue
                    cand_iv = (cand.norm_start, cand.norm_end)
                    if any(iou(cand_iv, prev) > cfg.nms_iou_threshold for prev in selected_intervals):
                        continue
                    proj_union = union_duration_fraction(selected_intervals + [cand_iv])
                    if selected_intervals and proj_union > cfg.max_total_duration_fraction + 1e-6:
                        continue

                    ig_bonus, reason_txt = self._information_gain_bonus(cand, missing, selected_intervals)
                    total_score = cand.final_rank_score + ig_bonus
                    if total_score > best_gain_score:
                        best_gain_score = total_score
                        best_cand = cand
                        best_reason = reason_txt

                cum_frac = union_duration_fraction(selected_intervals)
                rem_budget = max(0.0, cfg.max_total_duration_fraction - cum_frac)

                if best_cand is None or (step_idx > 1 and best_cand.final_rank_score < cfg.min_informative_score):
                    final_stop = StoppingReason.NO_MORE_INFORMATIVE_CANDIDATES
                    history.append(
                        AcquisitionStep(
                            step_index=step_idx,
                            missing_information=missing,
                            information_gain_reason="No remaining diverse candidate above informative score threshold within budget.",
                            cumulative_duration_fraction=round(cum_frac, 4),
                            remaining_duration_budget=round(rem_budget, 4),
                            stop_decision=StoppingReason.NO_MORE_INFORMATIVE_CANDIDATES,
                        )
                    )
                    break

                ev_item = self.analyzer.analyze_candidate(
                    cand=best_cand,
                    structured_hyp=structured_hyp,
                    evidence_id=f"ev_{step_idx:02d}",
                )
                collected.append(ev_item)
                selected_ids.add(best_cand.candidate_id)
                selected_intervals.append((best_cand.norm_start, best_cand.norm_end))

                cum_frac = union_duration_fraction(selected_intervals)
                rem_budget = max(0.0, cfg.max_total_duration_fraction - cum_frac)

                # Evaluate Module G conservative rule-based stopping conditions
                sup_items = [it for it in collected if it.category == EvidenceCategory.SUPPORTING]
                avg_unc = float(np.mean([it.uncertainty for it in collected]))
                step_stop = StoppingReason.CONTINUE

                if len(sup_items) >= 2 and not self._identify_missing_info(structured_hyp, collected):
                    step_stop = StoppingReason.SUFFICIENT_SUPPORTING_EVIDENCE
                elif len(collected) >= 2 and avg_unc >= cfg.max_uncertainty_threshold:
                    step_stop = StoppingReason.EXCESSIVE_UNCERTAINTY
                elif step_idx >= cfg.max_windows or rem_budget < cfg.min_single_window_fraction:
                    step_stop = StoppingReason.BUDGET_EXHAUSTED

                history.append(
                    AcquisitionStep(
                        step_index=step_idx,
                        missing_information=missing,
                        selected_evidence_id=ev_item.evidence_id,
                        selected_interval_seconds=(ev_item.start_seconds, ev_item.end_seconds),
                        selected_category=ev_item.category,
                        information_gain_reason=best_reason,
                        cumulative_duration_fraction=round(cum_frac, 4),
                        remaining_duration_budget=round(rem_budget, 4),
                        stop_decision=step_stop,
                    )
                )
                if step_stop != StoppingReason.CONTINUE:
                    final_stop = step_stop
                    break

        # Separate categories chronologically
        supporting = sorted(
            [it for it in collected if it.category == EvidenceCategory.SUPPORTING] + verified_support_items,
            key=lambda x: (x.start_seconds, x.end_seconds),
        )
        potential_counter = sorted(
            [it for it in collected if it.category == EvidenceCategory.POTENTIAL_COUNTER_EVIDENCE],
            key=lambda x: (x.start_seconds, x.end_seconds),
        )
        irrel_or_insuff = [
            it for it in collected if it.category in (EvidenceCategory.IRRELEVANT, EvidenceCategory.INSUFFICIENT)
        ]

        # Module H: Final Hypothesis Verification (conservative; never overclaims from similarity alone)
        status, verdict_conf, unc_explanation = self._verify_final_status(
            supporting=supporting,
            potential_counter=potential_counter,
            verified_contradictions=verified_contradictions,
            human_verified_support=verified_support_items,
            collected=collected,
        )

        all_relevant_ts = sorted(
            {(it.start_seconds, it.end_seconds) for it in supporting + potential_counter + verified_contradictions}
        )
        final_union = union_duration_fraction(selected_intervals)

        warnings = [
            f"Sequential acquisition used {cfg.policy_type} (rule-based operational defaults, not a learned policy).",
            "Similarity scores alone do not prove hypothesis truth or falsity; human verification is required for confirmed contradictions or high-stakes decisions.",
        ]
        if potential_counter and not verified_contradictions:
            warnings.append(
                f"{len(potential_counter)} potential counter-evidence segment(s) detected; flagged for human verification (not auto-labeled as verified contradiction)."
            )

        return HDEAPVerdict(
            video_id=video_id,
            video_duration_seconds=round(float(video_duration_seconds), 4),
            hypothesis=structured_hyp.raw_hypothesis,
            structured_hypothesis=structured_hyp,
            status=status,
            confidence=verdict_conf,
            uncertainty_explanation=unc_explanation,
            supporting_evidence=supporting,
            potential_counter_evidence=potential_counter,
            verified_contradictions=verified_contradictions,
            irrelevant_or_insufficient_count=len(irrel_or_insuff),
            relevant_timestamps=all_relevant_ts,
            investigation_history=history,
            stopping_reason=final_stop,
            policy_type=cfg.policy_type,
            budget_used={
                "windows_selected": len(collected),
                "max_windows": cfg.max_windows,
                "total_duration_fraction": round(final_union, 4),
                "max_total_duration_fraction": cfg.max_total_duration_fraction,
            },
            warnings=warnings,
            vram_summary=vram_summary or {},
        )

    @staticmethod
    def _verify_final_status(
        supporting: List[AnalyzedEvidenceItem],
        potential_counter: List[AnalyzedEvidenceItem],
        verified_contradictions: List[AnalyzedEvidenceItem],
        human_verified_support: List[AnalyzedEvidenceItem],
        collected: List[AnalyzedEvidenceItem],
    ) -> Tuple[HypothesisStatus, float, str]:
        """Strict conservative verdict logic — never produces a confident verdict from raw similarity alone."""
        if verified_contradictions:
            conf = round(float(np.mean([c.confidence for c in verified_contradictions])), 4)
            return (
                HypothesisStatus.CONTRADICTED,
                conf,
                "Human-verified contradictory evidence directly conflicts with the hypothesis.",
            )
        if human_verified_support and not potential_counter:
            conf = round(float(np.mean([s.confidence for s in human_verified_support])), 4)
            return (
                HypothesisStatus.SUPPORTED,
                conf,
                "Human-verified supporting evidence confirms the hypothesis with no conflicting segments.",
            )
        if not supporting and not potential_counter:
            avg_unc = float(np.mean([c.uncertainty for c in collected])) if collected else 1.0
            return (
                HypothesisStatus.INSUFFICIENT_EVIDENCE,
                round(max(0.05, min(0.35, 1.0 - avg_unc)), 4),
                "No candidate segment met supporting or conflicting visual thresholds; insufficient visual evidence to judge the hypothesis.",
            )
        if potential_counter and supporting:
            return (
                HypothesisStatus.UNVERIFIED,
                0.35,
                "Both candidate supporting segments and potential counter-evidence were found; pretrained encoders cannot resolve the conflict reliably—human review required.",
            )
        if potential_counter and not supporting:
            return (
                HypothesisStatus.UNVERIFIED,
                0.40,
                "Potential counter-evidence aligned higher than the hypothesis, but no trained contradiction verifier or human confirmation is available; marked UNVERIFIED pending human review.",
            )
        # Pretrained supporting candidates exist, but without human/calibrated verifier we stay conservative:
        mean_sup_conf = float(np.mean([s.confidence for s in supporting]))
        mean_unc = float(np.mean([s.uncertainty for s in supporting]))
        return (
            HypothesisStatus.UNVERIFIED,
            round(min(0.65, mean_sup_conf), 4),
            f"Localized {len(supporting)} candidate supporting segment(s) (mean uncertainty={mean_unc:.3f}), "
            "but pretrained similarity/ranking scores are not calibrated confirmation probabilities; human verification required before issuing SUPPORTED.",
        )
