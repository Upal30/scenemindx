"""
Feature 03 — Event Sequence Analysis Inference Engine.

Implements:
  - Chronological ordering & before/after/overlap pairwise matrix
  - Sequence Consistency Checker (chronological order verification)
  - Reversed Sequence Detector (sensitivity to reversed/shuffled event order)
  - Temporal Transition Analyzer (visual/motion/semantic continuity per step)
  - Missing-Event Detector (flags large gaps + sharp visual/motion discontinuities
    ONLY when supported by evidence, as an uncertain hypothesis)
  - Next-Event Prediction as a separate, explicitly uncertain task
  - Strict separation of temporal order from causality
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import torch
import torch.nn.functional as F

from phase3.feature_03_event_sequence.models.event_sequence_model import EventSequenceAnalysisModel
from phase3.shared_temporal_engine.schemas import TemporalEventToken
from phase3.shared_temporal_engine.token_builder import EventRepresentationStore


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(torch.linalg.norm(a).item())
    nb = float(torch.linalg.norm(b).item())
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())


class EventSequenceAnalysisEngine:
    """Feature 03 inference engine over the shared EventRepresentationStore."""

    def __init__(
        self,
        model: Optional[EventSequenceAnalysisModel] = None,
        is_model_trained: bool = False,
        missing_gap_threshold_fraction: float = 0.15,
        discontinuity_similarity_threshold: float = 0.45,
    ) -> None:
        self.model = model
        self.is_model_trained = bool(is_model_trained and model is not None)
        self.missing_gap_threshold_fraction = missing_gap_threshold_fraction
        self.discontinuity_similarity_threshold = discontinuity_similarity_threshold

    def check_sequence_consistency(
        self,
        events: Sequence[TemporalEventToken],
    ) -> Dict[str, Any]:
        """Verify chronological ordering, detect inversions, and flag reversed sequences."""
        n = len(events)
        if n < 2:
            return {
                "is_chronologically_consistent": True,
                "consistency_score": 1.0,
                "is_reversed_sequence": False,
                "num_pairs": 0,
                "num_inversions": 0,
                "overlapping_pairs": [],
                "inverted_pairs": [],
            }

        total_pairs = 0
        inversions = 0
        overlapping_pairs: List[Dict[str, Any]] = []
        inverted_pairs: List[Dict[str, Any]] = []

        for i in range(n):
            for j in range(i + 1, n):
                total_pairs += 1
                a, b = events[i], events[j]
                inter = max(0.0, min(a.end_seconds, b.end_seconds) - max(a.start_seconds, b.start_seconds))
                if inter > 1e-3:
                    overlapping_pairs.append(
                        {
                            "event_a": a.event_id,
                            "event_b": b.event_id,
                            "overlap_seconds": round(inter, 4),
                        }
                    )
                # Inversion: later-listed event strictly starts AND ends earlier than earlier-listed event
                if b.start_seconds < a.start_seconds - 1e-3 and b.end_seconds < a.end_seconds - 1e-3:
                    inversions += 1
                    inverted_pairs.append(
                        {
                            "listed_first": a.event_id,
                            "listed_second": b.event_id,
                            "first_start": a.start_seconds,
                            "second_start": b.start_seconds,
                        }
                    )

        consistency = 1.0 - (inversions / max(1, total_pairs))
        is_reversed = inversions > 0 and (inversions / max(1, total_pairs)) >= 0.60
        return {
            "is_chronologically_consistent": inversions == 0,
            "consistency_score": round(float(consistency), 4),
            "is_reversed_sequence": bool(is_reversed),
            "num_pairs": total_pairs,
            "num_inversions": inversions,
            "overlapping_pairs": overlapping_pairs,
            "inverted_pairs": inverted_pairs,
        }

    def analyze_transitions(
        self,
        store: EventRepresentationStore,
        event_order_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Analyze adjacent event transitions and flag evidence-supported missing-event gaps."""
        indices = list(event_order_indices) if event_order_indices is not None else list(range(store.num_events))
        dur = max(1e-4, store.video_duration_seconds)
        transitions: List[Dict[str, Any]] = []
        missing_event_hypotheses: List[Dict[str, Any]] = []

        for pos in range(len(indices) - 1):
            i, j = indices[pos], indices[pos + 1]
            ev_a, ev_b = store.events[i], store.events[j]
            gap_s = ev_b.start_seconds - ev_a.end_seconds
            gap_frac = max(0.0, gap_s) / dur
            vis_cont = _cos_sim(store.clip_embeddings[i], store.clip_embeddings[j])
            mot_cont = _cos_sim(store.r3d_embeddings[i], store.r3d_embeddings[j])
            shared_objs = sorted(set(ev_a.related_objects) & set(ev_b.related_objects))

            if gap_s < -1e-3:
                trans_type = "OVERLAPPING_TRANSITION"
            elif gap_s <= 1.0:
                trans_type = "IMMEDIATE_SUCCESSION"
            else:
                trans_type = "DELAYED_SUCCESSION"

            # Evidence-supported missing-event check: substantial unannotated gap + visual/motion jump
            missing_flag = (
                gap_frac >= self.missing_gap_threshold_fraction
                and min(vis_cont, mot_cont) < self.discontinuity_similarity_threshold
            )
            if missing_flag:
                gap_ref = store.evidence_system.register(
                    start_seconds=ev_a.end_seconds,
                    end_seconds=ev_b.start_seconds,
                    source_models=["Phase3-Feature03-TransitionAnalyzer", "CLIP-ViT-B/32", "R3D-18"],
                    note=f"Unobserved gap between {ev_a.event_id} and {ev_b.event_id}",
                )
                missing_event_hypotheses.append(
                    {
                        "between_events": [ev_a.event_id, ev_b.event_id],
                        "gap_start_seconds": ev_a.end_seconds,
                        "gap_end_seconds": ev_b.start_seconds,
                        "gap_duration_seconds": round(gap_s, 4),
                        "visual_continuity_clip": round(vis_cont, 4),
                        "motion_continuity_r3d": round(mot_cont, 4),
                        "evidence_ref": gap_ref.model_dump(),
                        "rationale": (
                            f"Gap of {gap_s:.2f}s ({gap_frac*100:.1f}% of video) accompanied by visual/motion "
                            f"discontinuity (CLIP={vis_cont:.2f}, R3D={mot_cont:.2f}); an intermediate "
                            "unsegmented event may have occurred (uncertain hypothesis)."
                        ),
                    }
                )

            transitions.append(
                {
                    "from_event_id": ev_a.event_id,
                    "to_event_id": ev_b.event_id,
                    "transition_type": trans_type,
                    "gap_seconds": round(float(gap_s), 4),
                    "visual_continuity_clip": round(vis_cont, 4),
                    "motion_continuity_r3d": round(mot_cont, 4),
                    "shared_objects": shared_objs,
                    "possible_missing_event": missing_flag,
                }
            )

        return {
            "transitions": transitions,
            "missing_event_hypotheses": missing_event_hypotheses,
        }

    def predict_next_event_uncertain(self, store: EventRepresentationStore) -> Dict[str, Any]:
        """Separate uncertain next-event prediction task with explicit uncertainty bounds."""
        if store.num_events == 0:
            return {
                "is_uncertain_prediction": True,
                "status": "INSUFFICIENT_HISTORY",
                "predicted_continuation": None,
                "uncertainty": 1.0,
                "confidence": 0.0,
                "disclaimer": "No observed events available for next-event forecasting.",
            }
        last_ev = store.events[-1]
        remaining_s = max(0.0, store.video_duration_seconds - last_ev.end_seconds)
        # Without a trained domain-specific sequence forecaster, keep uncertainty conservatively high
        unc = 0.72 if not self.is_model_trained else 0.45
        conf = round(1.0 - unc, 4)
        return {
            "is_uncertain_prediction": True,
            "status": "UNCERTAIN_CONTINUATION_HYPOTHESIS",
            "anchor_event_id": last_ev.event_id,
            "anchor_end_seconds": last_ev.end_seconds,
            "remaining_video_seconds": round(remaining_s, 4),
            "expected_participating_objects": list(last_ev.related_objects),
            "predicted_continuation": (
                f"Uncertain hypothesis: continuation or state transition involving "
                f"{last_ev.related_objects or ['current scene']} following {last_ev.event_id}."
            ),
            "uncertainty": unc,
            "confidence": conf,
            "disclaimer": (
                "Next-event prediction is an inherently uncertain extrapolation, NOT a proven "
                "causal consequence of prior events."
            ),
        }

    def analyze_sequence(
        self,
        store: EventRepresentationStore,
        custom_order_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Run complete Feature 03 sequence analysis on the shared EventRepresentationStore."""
        indices = list(custom_order_indices) if custom_order_indices is not None else list(range(store.num_events))
        ordered_events = [store.events[i] for i in indices]

        consistency = self.check_sequence_consistency(ordered_events)
        trans_info = self.analyze_transitions(store, event_order_indices=indices)
        next_pred = self.predict_next_event_uncertain(store)

        # Pairwise ordering summary
        pairwise_order: List[Dict[str, Any]] = []
        for a_pos in range(len(ordered_events)):
            for b_pos in range(a_pos + 1, len(ordered_events)):
                a, b = ordered_events[a_pos], ordered_events[b_pos]
                inter = max(0.0, min(a.end_seconds, b.end_seconds) - max(a.start_seconds, b.start_seconds))
                if inter > 1e-3:
                    rel = "OVERLAPS"
                elif a.end_seconds <= b.start_seconds:
                    rel = "BEFORE"
                else:
                    rel = "AFTER"
                pairwise_order.append(
                    {
                        "event_a": a.event_id,
                        "event_b": b.event_id,
                        "temporal_order": rel,
                        "start_delta_seconds": round(b.start_seconds - a.start_seconds, 4),
                    }
                )

        return {
            "video_id": store.video_id,
            "video_duration_seconds": store.video_duration_seconds,
            "model_status": (
                "TRAINED_PHASE3_MODEL"
                if self.is_model_trained
                else "PRETRAINED_TEMPORAL_SEQUENCE_ANALYSIS_NOT_FINE_TUNED"
            ),
            "ordered_event_ids": [e.event_id for e in ordered_events],
            "pairwise_ordering": pairwise_order,
            "sequence_consistency": consistency,
            "transitions": trans_info["transitions"],
            "missing_event_hypotheses": trans_info["missing_event_hypotheses"],
            "next_event_prediction": next_pred,
            "causal_disclaimer": "Chronological event ordering does NOT establish causality.",
        }
