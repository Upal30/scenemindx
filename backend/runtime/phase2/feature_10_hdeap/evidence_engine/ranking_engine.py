"""Module C — Evidence Ranking Engine with Duration Penalty, Uncertainty & Temporal NMS Diversity."""
from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from inference.feature_math import iou
from phase2.feature_10_hdeap.evidence_engine.schemas import (
    EvidenceCandidate,
    HDEAPBudgetConfig,
    RankedEvidenceCandidate,
)


def union_duration_fraction(intervals: List[Tuple[float, float]]) -> float:
    """Exact normalized union coverage in [0, 1] for a list of (norm_start, norm_end) intervals."""
    if not intervals:
        return 0.0
    ordered = sorted((max(0.0, float(a)), min(1.0, float(b))) for a, b in intervals if b > a)
    if not ordered:
        return 0.0
    total = 0.0
    cur_s, cur_e = ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return float(np.clip(total, 0.0, 1.0))


def compute_duration_penalty(duration_fraction: float, cfg: HDEAPBudgetConfig) -> Tuple[float, bool]:
    """Penalize overly broad windows to eliminate the V10 duration-coverage shortcut."""
    frac = float(duration_fraction)
    passes_cap = frac <= cfg.max_single_window_fraction + 1e-6
    if frac <= cfg.duration_target_fraction:
        return 0.0, passes_cap
    if passes_cap:
        denom = max(1e-6, cfg.max_single_window_fraction - cfg.duration_target_fraction)
        ratio = (frac - cfg.duration_target_fraction) / denom
        return float(cfg.duration_penalty_weight * (ratio ** 1.5)), True
    excess = frac - cfg.max_single_window_fraction
    return float(cfg.duration_penalty_weight + 1.5 * excess), False


def compute_candidate_uncertainty(cand: EvidenceCandidate) -> float:
    """Estimate epistemic/signal uncertainty from multi-modal agreement and visual strength."""
    vis_norm = float(np.clip((cand.visual_similarity + 0.2) / 0.6, 0.0, 1.0))
    exp_norm = float(np.clip((cand.expected_evidence_similarity + 0.2) / 0.6, 0.0, 1.0))
    signals = [vis_norm, exp_norm, float(np.clip(cand.motion_consistency, 0.0, 1.0))]
    if cand.detected_objects:
        signals.append(float(np.clip(cand.object_participation, 0.0, 1.0)))
    if cand.v10_ranker_score is not None:
        signals.append(float(np.clip(cand.v10_ranker_score, 0.0, 1.0)))

    disagreement = float(np.std(signals))
    weak_vis_penalty = float(np.clip(1.0 - vis_norm, 0.0, 1.0))
    conflict_ambiguity = (
        0.15 if abs(cand.visual_similarity - cand.conflicting_visual_similarity) < 0.03 and cand.conflicting_visual_similarity > 0.20 else 0.0
    )
    unc = 0.45 * weak_vis_penalty + 0.40 * min(1.0, disagreement * 2.2) + conflict_ambiguity
    return round(float(np.clip(unc, 0.0, 1.0)), 5)


class EvidenceRankingEngine:
    """Module C: Multi-signal evidence ranker with duration penalty and temporal NMS diversity."""

    def rank(
        self,
        candidates: List[EvidenceCandidate],
        budget: Optional[HDEAPBudgetConfig] = None,
    ) -> List[RankedEvidenceCandidate]:
        cfg = budget or HDEAPBudgetConfig()
        if not candidates:
            return []

        # Min-max normalize relative signals within this video's candidate pool
        vis_arr = np.asarray([c.visual_similarity for c in candidates], dtype=np.float32)
        exp_arr = np.asarray([c.expected_evidence_similarity for c in candidates], dtype=np.float32)
        ctx_arr = np.asarray([c.temporal_context_contrast for c in candidates], dtype=np.float32)

        def _norm01(a: np.ndarray) -> np.ndarray:
            lo, hi = float(a.min()), float(a.max())
            if hi - lo < 1e-6:
                return np.full_like(a, 0.5)
            return (a - lo) / (hi - lo)

        vis_n = _norm01(vis_arr)
        exp_n = _norm01(exp_arr)
        ctx_n = _norm01(ctx_arr)

        ranked: List[RankedEvidenceCandidate] = []
        for i, c in enumerate(candidates):
            v10_part = float(c.v10_ranker_score) if c.v10_ranker_score is not None else float(vis_n[i])
            v8_part = float(c.v8_discriminative_score) if c.v8_discriminative_score is not None else float(ctx_n[i])

            # Multi-signal relevance score in [0, 1]
            raw_score = (
                0.28 * float(vis_n[i])
                + 0.18 * float(exp_n[i])
                + 0.14 * float(ctx_n[i])
                + 0.12 * float(np.clip(c.object_participation, 0.0, 1.0))
                + 0.08 * float(np.clip(c.motion_consistency, 0.0, 1.0))
                + 0.12 * float(np.clip(v10_part, 0.0, 1.0))
                + 0.08 * float(np.clip(v8_part, 0.0, 1.0))
            )

            dur_pen, passes_cap = compute_duration_penalty(c.duration_fraction, cfg)
            unc = compute_candidate_uncertainty(c)
            # Small uncertainty discount so high-uncertainty windows don't outrank clearer ones
            final_score = float(raw_score - dur_pen - 0.10 * unc)

            ranked.append(
                RankedEvidenceCandidate(
                    **c.model_dump(),
                    raw_combined_score=round(raw_score, 5),
                    duration_penalty=round(dur_pen, 5),
                    diversity_bonus=0.0,
                    uncertainty=unc,
                    final_rank_score=round(final_score, 5),
                    passes_duration_cap=passes_cap,
                )
            )

        ranked.sort(key=lambda r: (-r.final_rank_score, r.duration_fraction, r.norm_start))
        return ranked

    def select_diverse_top_k(
        self,
        ranked: List[RankedEvidenceCandidate],
        budget: Optional[HDEAPBudgetConfig] = None,
    ) -> List[RankedEvidenceCandidate]:
        """Select diverse, non-redundant windows obeying NMS IoU cap and total duration budget."""
        cfg = budget or HDEAPBudgetConfig()
        selected: List[RankedEvidenceCandidate] = []
        selected_intervals: List[Tuple[float, float]] = []

        # Prefer windows that pass single-window duration cap first
        pool_cands = [r for r in ranked if r.passes_duration_cap] or list(ranked)

        while len(selected) < cfg.max_windows:
            best_cand: Optional[RankedEvidenceCandidate] = None
            best_mmr = -1e9

            for cand in pool_cands:
                if any(cand.candidate_id == s.candidate_id for s in selected):
                    continue
                cand_iv = (cand.norm_start, cand.norm_end)
                # Strict Temporal NMS
                if any(iou(cand_iv, prev_iv) > cfg.nms_iou_threshold for prev_iv in selected_intervals):
                    continue
                # Enforce total duration budget (allow at least 1 window even if slightly over)
                projected_union = union_duration_fraction(selected_intervals + [cand_iv])
                if selected and projected_union > cfg.max_total_duration_fraction + 1e-6:
                    continue

                # MMR diversity bonus: reward temporal separation from already selected windows
                if selected_intervals:
                    max_ov = max(iou(cand_iv, prev_iv) for prev_iv in selected_intervals)
                    div_bonus = 0.08 * (1.0 - max_ov)
                else:
                    div_bonus = 0.0
                mmr_score = cand.final_rank_score + div_bonus
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_cand = cand.model_copy(update={"diversity_bonus": round(div_bonus, 5)})

            if best_cand is None:
                break
            selected.append(best_cand)
            selected_intervals.append((best_cand.norm_start, best_cand.norm_end))

        return selected
