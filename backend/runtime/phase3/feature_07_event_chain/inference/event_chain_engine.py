"""
Feature 07 — Event Chain Analysis Inference Engine.

Goes beyond simple next-event prediction:
  A. Event Chain Graph (chronological directed transition graph)
  B. Multi-hop temporal chain construction & ranking (top-k chains)
  C. Historical event retrieval for any anchor event
  D. Chain consistency verification (chronological monotonicity, acyclic, traceable refs)
  E. Evidence-grounded chain explanation with explicit uncertainty and strict
     non-causal disclaimer (A -> B does NOT automatically mean A caused B).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

import torch
import torch.nn.functional as F

from phase3.feature_07_event_chain.models.event_chain_model import EventChainAnalysisModel
from phase3.shared_temporal_engine.schemas import EvidenceReference
from phase3.shared_temporal_engine.token_builder import EventRepresentationStore


class EventChainNode(BaseModel):
    """Exact required Feature 07 Event Chain node schema (all 10 required fields)."""

    event_id: str
    event_description: str
    start_timestamp: float = Field(..., ge=0.0)
    end_timestamp: float = Field(..., gt=0.0)
    related_objects: List[str] = Field(default_factory=list)
    previous_event: Optional[str] = None
    next_event: Optional[str] = None
    relationship_type: str = "TEMPORAL_SUCCESSION"
    evidence_reference: EvidenceReference
    confidence: float = Field(..., ge=0.0, le=1.0)


class RankedEventChain(BaseModel):
    """A complete ranked multi-step event chain with consistency & non-causal metadata."""

    chain_id: str
    rank: int
    nodes: List[EventChainNode]
    chain_score: float
    num_hops: int
    is_consistent: bool
    consistency_checks: Dict[str, bool]
    dependency_hypotheses: List[str] = Field(default_factory=list)
    evidence_grounded_explanation: str
    uncertainty: float = Field(..., ge=0.0, le=1.0)
    causal_disclaimer: str = (
        "Temporal succession (A -> B) does NOT prove causality. Any dependency statements "
        "are unverified hypotheses unless validated with dedicated causal evidence."
    )


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(torch.linalg.norm(a).item())
    nb = float(torch.linalg.norm(b).item())
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())


class EventChainAnalysisEngine:
    """Feature 07 multi-hop event chain graph & ranking engine."""

    def __init__(
        self,
        model: Optional[EventChainAnalysisModel] = None,
        is_model_trained: bool = False,
    ) -> None:
        self.model = model
        self.is_model_trained = bool(is_model_trained and model is not None)

    def _score_transition(
        self,
        store: EventRepresentationStore,
        i: int,
        j: int,
    ) -> Tuple[float, str, List[str]]:
        """Score directed chronological transition i -> j using multimodal continuity + objects."""
        ev_i, ev_j = store.events[i], store.events[j]
        dur = max(1e-4, store.video_duration_seconds)
        gap_s = ev_j.start_seconds - ev_i.end_seconds
        vis_sim = _cos_sim(store.clip_embeddings[i], store.clip_embeddings[j])
        mot_sim = _cos_sim(store.r3d_embeddings[i], store.r3d_embeddings[j])
        txt_sim = _cos_sim(store.text_embeddings[i], store.text_embeddings[j])
        shared_objs = sorted(set(ev_i.related_objects) & set(ev_j.related_objects))
        obj_bonus = min(1.0, len(shared_objs) / 2.0)

        # Temporal proximity decay (closer chronological events get higher transition affinity)
        norm_gap = max(0.0, gap_s) / dur
        prox = max(0.0, 1.0 - 1.5 * norm_gap)

        score = (
            0.30 * max(0.0, vis_sim)
            + 0.25 * max(0.0, mot_sim)
            + 0.15 * max(0.0, txt_sim)
            + 0.15 * obj_bonus
            + 0.15 * prox
        )
        score = float(max(0.05, min(0.95, score)))

        if gap_s < -1e-3:
            rel_type = "OVERLAPPING_CONTINUATION"
        elif shared_objs and score >= 0.45:
            rel_type = "SHARED_OBJECT_PROGRESSION"
        elif shared_objs:
            rel_type = "DEPENDENCY_HYPOTHESIS"
        else:
            rel_type = "TEMPORAL_SUCCESSION"

        return round(score, 4), rel_type, shared_objs

    def build_event_chain_graph(self, store: EventRepresentationStore) -> Dict[str, Any]:
        """Module A: Build chronological directed Event Chain Graph (acyclic forward transitions)."""
        n = store.num_events
        edges: List[Dict[str, Any]] = []
        adj: Dict[int, List[Tuple[int, float, str, List[str]]]] = {i: [] for i in range(n)}

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                ev_i, ev_j = store.events[i], store.events[j]
                # Chronological forward constraint: j must start at or after i starts, and end after i starts
                if ev_j.start_seconds >= ev_i.start_seconds and ev_j.end_seconds > ev_i.start_seconds:
                    if ev_j.start_seconds == ev_i.start_seconds and j < i:
                        continue
                    sc, rel_type, shared = self._score_transition(store, i, j)
                    adj[i].append((j, sc, rel_type, shared))
                    edges.append(
                        {
                            "from_event_id": ev_i.event_id,
                            "to_event_id": ev_j.event_id,
                            "transition_score": sc,
                            "relationship_type": rel_type,
                            "shared_objects": shared,
                            "gap_seconds": round(ev_j.start_seconds - ev_i.end_seconds, 4),
                        }
                    )

        return {"num_nodes": n, "edges": edges, "adjacency": adj}

    def retrieve_historical_events(
        self,
        store: EventRepresentationStore,
        anchor_event_id: str,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant historical events occurring prior to `anchor_event_id`."""
        anchor_idx = store.event_index(anchor_event_id)
        anchor_ev = store.events[anchor_idx]
        candidates: List[Tuple[float, int, str, List[str]]] = []
        for idx in range(store.num_events):
            if idx == anchor_idx:
                continue
            ev = store.events[idx]
            if ev.start_seconds <= anchor_ev.start_seconds:
                sc, rel_type, shared = self._score_transition(store, idx, anchor_idx)
                candidates.append((sc, idx, rel_type, shared))
        candidates.sort(key=lambda x: x[0], reverse=True)
        results: List[Dict[str, Any]] = []
        for sc, idx, rel_type, shared in candidates[:top_k]:
            ev = store.events[idx]
            results.append(
                {
                    "event_id": ev.event_id,
                    "description": ev.description,
                    "start_timestamp": ev.start_seconds,
                    "end_timestamp": ev.end_seconds,
                    "relevance_score": sc,
                    "relationship_to_anchor": rel_type,
                    "shared_objects": shared,
                    "evidence_reference": ev.evidence_ref.model_dump(),
                }
            )
        return results

    @staticmethod
    def verify_chain_consistency(nodes: List[EventChainNode], video_duration: float) -> Tuple[bool, Dict[str, bool]]:
        """Verify chronological monotonicity, acyclicity, linkage, and timestamp bounds."""
        seen_ids = set()
        acyclic = True
        monotonic_starts = True
        valid_bounds = True
        valid_links = True

        for idx, node in enumerate(nodes):
            if node.event_id in seen_ids:
                acyclic = False
            seen_ids.add(node.event_id)
            if not (0.0 <= node.start_timestamp < node.end_timestamp <= video_duration + 1e-3):
                valid_bounds = False
            if idx > 0 and node.start_timestamp < nodes[idx - 1].start_timestamp - 1e-3:
                monotonic_starts = False
            expected_prev = nodes[idx - 1].event_id if idx > 0 else None
            expected_next = nodes[idx + 1].event_id if idx + 1 < len(nodes) else None
            if node.previous_event != expected_prev or node.next_event != expected_next:
                valid_links = False

        checks = {
            "acyclic": acyclic,
            "monotonic_starts": monotonic_starts,
            "valid_timestamp_bounds": valid_bounds,
            "valid_prev_next_links": valid_links,
        }
        return all(checks.values()), checks

    def analyze_event_chains(
        self,
        store: EventRepresentationStore,
        max_chain_length: int = 5,
        top_k_chains: int = 3,
    ) -> Dict[str, Any]:
        """Construct, rank, verify, and explain multi-step event chains for a video."""
        n = store.num_events
        if n == 0:
            return {
                "video_id": store.video_id,
                "model_status": "PRETRAINED_MULTI_HOP_CHAIN_REASONER_NOT_FINE_TUNED",
                "chains": [],
                "graph_summary": {"num_nodes": 0, "num_edges": 0},
                "causal_disclaimer": "Temporal succession does not prove causality.",
            }

        graph = self.build_event_chain_graph(store)
        adj = graph["adjacency"]

        # Beam-like enumeration of chronological multi-hop paths (length >= 2 when n >= 2)
        raw_paths: List[Tuple[List[int], List[float], List[str], List[List[str]]]] = []

        def _dfs(
            path: List[int],
            scores: List[float],
            rels: List[str],
            shared_list: List[List[str]],
        ) -> None:
            if len(path) >= 2 or n == 1:
                raw_paths.append((list(path), list(scores), list(rels), list(shared_list)))
            if len(path) >= max_chain_length:
                return
            cur = path[-1]
            # Follow top-2 outgoing chronological transitions per node to keep search bounded
            next_edges = sorted(adj[cur], key=lambda x: x[1], reverse=True)[:2]
            for nxt, sc, rtype, sh in next_edges:
                if nxt not in path:
                    path.append(nxt)
                    scores.append(sc)
                    rels.append(rtype)
                    shared_list.append(sh)
                    _dfs(path, scores, rels, shared_list)
                    path.pop()
                    scores.pop()
                    rels.pop()
                    shared_list.pop()

        for start_idx in range(min(n, 4)):
            _dfs([start_idx], [], [], [])

        # Rank paths by mean transition score + slight bonus for multi-hop coverage (up to 4 hops)
        def _chain_rank_score(item: Tuple[List[int], List[float], List[str], List[List[str]]]) -> float:
            path, scores, _, _ = item
            mean_sc = sum(scores) / len(scores) if scores else 0.5
            hop_bonus = 0.05 * min(3, len(path) - 1)
            return round(min(0.95, mean_sc + hop_bonus), 4)

        raw_paths.sort(key=_chain_rank_score, reverse=True)

        ranked_chains: List[RankedEventChain] = []
        seen_signatures = set()
        for path, scores, rels, shared_list in raw_paths:
            sig = tuple(path)
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)

            nodes: List[EventChainNode] = []
            dep_hyps: List[str] = []
            for pos, idx in enumerate(path):
                ev = store.events[idx]
                prev_id = store.events[path[pos - 1]].event_id if pos > 0 else None
                next_id = store.events[path[pos + 1]].event_id if pos + 1 < len(path) else None
                rel_type = rels[pos - 1] if pos > 0 else "CHAIN_START"
                step_conf = scores[pos - 1] if pos > 0 else ev.confidence
                if pos > 0 and shared_list[pos - 1]:
                    dep_hyps.append(
                        f"Hypothesis (unverified): {prev_id} -> {ev.event_id} shares objects "
                        f"{shared_list[pos - 1]} ({rel_type}); temporal succession is not proven causality."
                    )
                nodes.append(
                    EventChainNode(
                        event_id=ev.event_id,
                        event_description=ev.description,
                        start_timestamp=ev.start_seconds,
                        end_timestamp=ev.end_seconds,
                        related_objects=list(ev.related_objects),
                        previous_event=prev_id,
                        next_event=next_id,
                        relationship_type=rel_type,
                        evidence_reference=ev.evidence_ref,
                        confidence=round(float(step_conf), 4),
                    )
                )

            c_score = _chain_rank_score((path, scores, rels, shared_list))
            is_cons, checks = self.verify_chain_consistency(nodes, store.video_duration_seconds)
            chain_str = " -> ".join(
                f"{nd.event_id} [{nd.start_timestamp:.1f}s-{nd.end_timestamp:.1f}s]" for nd in nodes
            )
            explanation = (
                f"Evidence-grounded {len(nodes) - 1}-hop temporal progression: {chain_str}. "
                f"Mean transition confidence={c_score:.2f}. "
                "Note: Temporal succession does not prove causal responsibility."
            )
            unc = round(float(max(0.20, min(0.85, 1.0 - c_score))), 4)

            ranked_chains.append(
                RankedEventChain(
                    chain_id=f"chain_{len(ranked_chains) + 1:03d}",
                    rank=len(ranked_chains) + 1,
                    nodes=nodes,
                    chain_score=c_score,
                    num_hops=max(0, len(nodes) - 1),
                    is_consistent=is_cons,
                    consistency_checks=checks,
                    dependency_hypotheses=dep_hyps,
                    evidence_grounded_explanation=explanation,
                    uncertainty=unc,
                )
            )
            if len(ranked_chains) >= top_k_chains:
                break

        return {
            "video_id": store.video_id,
            "video_duration_seconds": store.video_duration_seconds,
            "model_status": (
                "TRAINED_PHASE3_MODEL"
                if self.is_model_trained
                else "PRETRAINED_MULTI_HOP_CHAIN_REASONER_NOT_FINE_TUNED"
            ),
            "chains": [c.model_dump() for c in ranked_chains],
            "graph_summary": {
                "num_nodes": graph["num_nodes"],
                "num_directed_edges": len(graph["edges"]),
            },
            "causal_disclaimer": (
                "A -> B temporal progression does NOT prove A caused B; causal claims require "
                "dedicated interventional or human-verified causal evidence."
            ),
        }
