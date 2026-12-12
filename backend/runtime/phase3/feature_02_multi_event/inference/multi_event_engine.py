"""
Feature 02 — Multi-Event Reasoning Inference Engine & Evidence-Aware Answer Generator.

Operates on the shared EventRepresentationStore (zero duplicate video decoding):
  1. Builds the Temporal Relation Graph with explicit relation types:
     BEFORE, AFTER, OVERLAPS, CO_OCCURS, INTERACTS, UNKNOWN.
  2. Performs event co-occurrence analysis, overlap detection, object-grounded
     interaction analysis, and non-causal dependency hypothesis generation.
  3. Supports multi-event comparison and evidence-grounded multi-event QA.
  4. Never infers causal proof from temporal proximity alone.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F

from phase3.feature_02_multi_event.models.multi_event_model import (
    RELATION_LABELS,
    MultiEventReasoningModel,
)
from phase3.pretrained.encoder_bridge import Phase3PretrainedBridge
from phase3.shared_temporal_engine.schemas import (
    EventRelationEdge,
    EventRelationType,
    TemporalEventToken,
    TemporalRelationGraph,
)
from phase3.shared_temporal_engine.token_builder import EventRepresentationStore


def _temporal_iou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return float(inter / union) if union > 1e-6 else 0.0


class MultiEventReasoningEngine:
    """Feature 02 inference engine combining pretrained representations + temporal geometry."""

    def __init__(
        self,
        bridge: Optional[Phase3PretrainedBridge] = None,
        model: Optional[MultiEventReasoningModel] = None,
        is_model_trained: bool = False,
    ) -> None:
        self.bridge = bridge
        self.model = model
        self.is_model_trained = bool(is_model_trained and model is not None)

    def _cosine_sim(self, a: torch.Tensor, b: torch.Tensor) -> float:
        if a.numel() == 0 or b.numel() == 0:
            return 0.0
        na = float(torch.linalg.norm(a).item())
        nb = float(torch.linalg.norm(b).item())
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

    def analyze_event_pair(
        self,
        store: EventRepresentationStore,
        idx_a: int,
        idx_b: int,
        neural_rel_probs: Optional[torch.Tensor] = None,
    ) -> EventRelationEdge:
        ev_a = store.events[idx_a]
        ev_b = store.events[idx_b]

        tiou = _temporal_iou((ev_a.start_seconds, ev_a.end_seconds), (ev_b.start_seconds, ev_b.end_seconds))
        shared_objs = sorted(set(ev_a.related_objects) & set(ev_b.related_objects))
        shared_tracks = sorted(set(ev_a.track_ids) & set(ev_b.track_ids))
        vis_sim = self._cosine_sim(store.clip_embeddings[idx_a], store.clip_embeddings[idx_b])
        mot_sim = self._cosine_sim(store.r3d_embeddings[idx_a], store.r3d_embeddings[idx_b])

        gap_a_to_b = ev_b.start_seconds - ev_a.end_seconds
        gap_b_to_a = ev_a.start_seconds - ev_b.end_seconds

        # Determine grounded temporal/relational type
        if tiou >= 0.60:
            if shared_objs or shared_tracks:
                relation = EventRelationType.INTERACTS
                conf = min(0.88, 0.55 + 0.20 * tiou + 0.13 * max(0.0, vis_sim))
                rationale = (
                    f"High temporal co-occurrence (IoU={tiou:.2f}) with shared visual objects "
                    f"{shared_objs or shared_tracks}; indicates plausible interaction."
                )
            else:
                relation = EventRelationType.CO_OCCURS
                conf = min(0.85, 0.55 + 0.25 * tiou)
                rationale = f"Events co-occur across most of their duration (temporal IoU={tiou:.2f})."
        elif tiou > 0.0:
            if (shared_objs or shared_tracks) and (vis_sim >= 0.40 or mot_sim >= 0.40):
                relation = EventRelationType.INTERACTS
                conf = min(0.82, 0.50 + 0.18 * tiou + 0.14 * max(vis_sim, mot_sim))
                rationale = (
                    f"Overlapping intervals (IoU={tiou:.2f}) sharing objects {shared_objs} "
                    f"with visual/motion continuity (CLIP={vis_sim:.2f}, R3D={mot_sim:.2f})."
                )
            else:
                relation = EventRelationType.OVERLAPS
                conf = min(0.85, 0.58 + 0.22 * tiou)
                rationale = f"Partial temporal overlap (IoU={tiou:.2f})."
        elif gap_a_to_b >= 0.0:
            relation = EventRelationType.BEFORE
            conf = 0.85
            rationale = f"{ev_a.event_id} ends {gap_a_to_b:.2f}s before {ev_b.event_id} starts."
        elif gap_b_to_a >= 0.0:
            relation = EventRelationType.AFTER
            conf = 0.85
            rationale = f"{ev_a.event_id} starts {gap_b_to_a:.2f}s after {ev_b.event_id} ends."
        else:
            relation = EventRelationType.UNKNOWN
            conf = 0.30
            rationale = "Temporal relation could not be resolved cleanly."

        # If a genuinely trained neural model is attached, blend its probability
        if self.is_model_trained and neural_rel_probs is not None:
            pred_idx = int(torch.argmax(neural_rel_probs).item())
            neural_conf = float(neural_rel_probs[pred_idx].item())
            if neural_conf >= 0.65:
                relation = EventRelationType(RELATION_LABELS[pred_idx])
                conf = round(0.5 * conf + 0.5 * neural_conf, 4)

        # Non-causal dependency hypothesis (only when chronological + shared visual/object continuity)
        dep_hyp: Optional[str] = None
        if relation == EventRelationType.BEFORE and (shared_objs or shared_tracks) and gap_a_to_b <= 10.0:
            dep_hyp = (
                f"Hypothesis (unverified): {ev_b.event_id} may depend on state from {ev_a.event_id} "
                f"via shared entities {shared_objs or shared_tracks} (gap={gap_a_to_b:.2f}s). "
                "Temporal succession alone does not prove causality."
            )

        span_s = min(ev_a.start_seconds, ev_b.start_seconds)
        span_e = max(ev_a.end_seconds, ev_b.end_seconds)
        edge_ref = store.evidence_system.register(
            start_seconds=span_s,
            end_seconds=span_e,
            frame_indices=sorted(set(ev_a.evidence_ref.frame_indices + ev_b.evidence_ref.frame_indices)),
            object_labels=shared_objs,
            track_ids=shared_tracks,
            source_models=["Phase3-Feature02-MultiEvent", "CLIP-ViT-B/32", "R3D-18"],
            note=f"Pair evidence for {ev_a.event_id} -> {ev_b.event_id} ({relation.value})",
        )

        return EventRelationEdge(
            source_event_id=ev_a.event_id,
            target_event_id=ev_b.event_id,
            relation=relation,
            confidence=round(float(conf), 4),
            temporal_gap_seconds=round(float(gap_a_to_b), 4),
            overlap_iou=round(float(tiou), 4),
            shared_objects=shared_objs,
            visual_similarity=round(float(vis_sim), 4),
            motion_continuity=round(float(mot_sim), 4),
            dependency_hypothesis=dep_hyp,
            evidence_ref=edge_ref,
            rationale=rationale,
        )

    def build_temporal_relation_graph(self, store: EventRepresentationStore) -> TemporalRelationGraph:
        """Build complete Temporal Relation Graph for all event pairs in the video."""
        n = store.num_events
        neural_probs: Optional[torch.Tensor] = None
        if self.is_model_trained and self.model is not None and n > 0:
            with torch.inference_mode():
                out = self.model(
                    store.clip_embeddings.unsqueeze(0),
                    store.r3d_embeddings.unsqueeze(0),
                    store.text_embeddings.unsqueeze(0),
                    store.temporal_boxes.unsqueeze(0),
                )
                neural_probs = torch.softmax(out["relation_logits"][0], dim=-1)

        edges: List[EventRelationEdge] = []
        rel_counts = {r.value: 0 for r in EventRelationType}
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                edge = self.analyze_event_pair(
                    store, i, j, neural_rel_probs=(neural_probs[i, j] if neural_probs is not None else None)
                )
                edges.append(edge)
                rel_counts[edge.relation.value] += 1

        co_occurring = [e for e in edges if e.relation in (EventRelationType.CO_OCCURS, EventRelationType.OVERLAPS)]
        interactions = [e for e in edges if e.relation == EventRelationType.INTERACTS]
        dep_hyps = [e.dependency_hypothesis for e in edges if e.dependency_hypothesis]

        return TemporalRelationGraph(
            video_id=store.video_id,
            video_duration_seconds=store.video_duration_seconds,
            events=list(store.events),
            edges=edges,
            model_status=(
                "TRAINED_PHASE3_MODEL"
                if self.is_model_trained
                else "PRETRAINED_GEOMETRIC_RELATIONAL_INFERENCE_NOT_FINE_TUNED"
            ),
            summary={
                "num_events": n,
                "num_directed_edges": len(edges),
                "relation_counts": rel_counts,
                "num_overlapping_or_cooccurring_pairs": len(co_occurring) // 2,
                "num_interaction_pairs": len(interactions) // 2,
                "num_dependency_hypotheses": len(dep_hyps),
            },
        )

    def compare_events(
        self,
        store: EventRepresentationStore,
        event_id_a: str,
        event_id_b: str,
    ) -> Dict[str, Any]:
        """Multi-event structured comparison grounded in timestamps, objects, and embeddings."""
        idx_a = store.event_index(event_id_a)
        idx_b = store.event_index(event_id_b)
        ev_a = store.events[idx_a]
        ev_b = store.events[idx_b]
        edge = self.analyze_event_pair(store, idx_a, idx_b)

        return {
            "event_a": ev_a.model_dump(),
            "event_b": ev_b.model_dump(),
            "relation": edge.relation.value,
            "temporal_gap_seconds": edge.temporal_gap_seconds,
            "overlap_iou": edge.overlap_iou,
            "duration_difference_seconds": round(ev_a.duration_seconds - ev_b.duration_seconds, 4),
            "shared_objects": edge.shared_objects,
            "unique_to_a_objects": sorted(set(ev_a.related_objects) - set(ev_b.related_objects)),
            "unique_to_b_objects": sorted(set(ev_b.related_objects) - set(ev_a.related_objects)),
            "visual_similarity_clip": edge.visual_similarity,
            "motion_continuity_r3d": edge.motion_continuity,
            "dependency_hypothesis": edge.dependency_hypothesis,
            "causal_disclaimer": edge.causal_disclaimer,
            "evidence_ref": edge.evidence_ref.model_dump(),
        }

    def answer_multi_event_question(
        self,
        store: EventRepresentationStore,
        graph: TemporalRelationGraph,
        question: str,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Module E: Evidence-aware multi-event answer generator.
        Grounds answers strictly in retrieved event timestamps, relation edges, and objects.
        """
        if store.num_events == 0:
            return {
                "question": question,
                "answer": "No events were detected in this video; cannot answer multi-event question.",
                "cited_events": [],
                "cited_edges": [],
                "confidence": 0.0,
                "causal_disclaimer": "No causal claim is made.",
            }

        # Score each event against the question using MiniLM + CLIP text embeddings (or lexical fallback)
        scores: List[float] = []
        if self.bridge is not None:
            q_minilm = self.bridge.encode_texts_minilm([question])[0]
            q_clip = self.bridge.encode_texts_clip([question])[0]
            for idx in range(store.num_events):
                s_txt = self._cosine_sim(q_minilm, store.text_embeddings[idx])
                s_vis = self._cosine_sim(q_clip, store.clip_embeddings[idx])
                scores.append(0.55 * s_txt + 0.45 * s_vis)
        else:
            q_words = set(question.lower().split())
            for ev in store.events:
                e_words = set(ev.description.lower().split()) | {o.lower() for o in ev.related_objects}
                overlap = len(q_words & e_words) / max(1, len(q_words))
                scores.append(float(overlap))

        ranked_indices = sorted(range(store.num_events), key=lambda i: scores[i], reverse=True)[:top_k]
        cited_events = [store.events[i] for i in ranked_indices]
        cited_ids = {ev.event_id for ev in cited_events}
        cited_edges = [
            e
            for e in graph.edges
            if e.source_event_id in cited_ids and e.target_event_id in cited_ids
        ]

        # Synthesize concise, strictly evidence-grounded answer
        ev_summaries = [
            f"{ev.event_id} [{ev.start_seconds:.2f}s-{ev.end_seconds:.2f}s]: {ev.description}"
            for ev in cited_events
        ]
        rel_summaries = [
            f"{e.source_event_id} {e.relation.value} {e.target_event_id} (conf={e.confidence:.2f})"
            for e in cited_edges[:4]
        ]
        answer_text = (
            "Evidence-grounded multi-event summary: "
            + "; ".join(ev_summaries)
            + (
                f". Observed temporal/relational links: {', '.join(rel_summaries)}."
                if rel_summaries
                else "."
            )
            + " Note: Temporal ordering or co-occurrence does not prove causality."
        )

        best_score = max(scores) if scores else 0.0
        conf = round(float(max(0.15, min(0.85, 0.35 + 0.5 * max(0.0, best_score)))), 4)
        return {
            "question": question,
            "answer": answer_text,
            "cited_events": [ev.model_dump() for ev in cited_events],
            "cited_edges": [e.model_dump() for e in cited_edges[:6]],
            "confidence": conf,
            "causal_disclaimer": "Temporal proximity or ordering does not establish proven causality.",
        }
