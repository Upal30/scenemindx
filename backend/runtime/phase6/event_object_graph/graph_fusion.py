"""
Phase 6 Unified Event-Object Graph Fusion.

Combines compatible entities and links from Features 04, 05, 06, 07, 09, and 10
using all 9 required relationship types:
  BEFORE, AFTER, OVERLAPS, PARTICIPATES_IN, TRACKED_AS, ASSOCIATED_WITH,
  INTERACTION_CANDIDATE, SUPPORTS, CONTRADICTS.

Strictly keeps candidate relationships (is_verified=False) distinct from verified
relationships, never treats presence as interaction or temporal succession as causality.
"""

from __future__ import annotations

from typing import Any, Dict, List
from phase6.schemas.contracts import (
    UnifiedGraphEdge,
    UnifiedGraphNode,
    UnifiedGraphRelation,
)


class UnifiedEventObjectGraph:
    """Fused multi-feature graph of events, objects, tracks, actions, and evidence."""

    def __init__(self, video_id: str) -> None:
        self.video_id = video_id
        self.nodes: Dict[str, UnifiedGraphNode] = {}
        self.edges: List[UnifiedGraphEdge] = []

    def add_node(self, node: UnifiedGraphNode) -> None:
        if node.node_id in self.nodes:
            existing = self.nodes[node.node_id]
            merged_sources = sorted(set(existing.source_features + node.source_features))
            self.nodes[node.node_id] = existing.model_copy(
                update={"source_features": merged_sources}
            )
        else:
            self.nodes[node.node_id] = node

    def add_edge(self, edge: UnifiedGraphEdge) -> None:
        # Avoid duplicate (source, target, relation, source_feature) edges
        for prev in self.edges:
            if (
                prev.source_id == edge.source_id
                and prev.target_id == edge.target_id
                and prev.relation == edge.relation
                and prev.source_feature == edge.source_feature
            ):
                return
        self.edges.append(edge)

    @classmethod
    def build_from_feature_outputs(
        cls,
        video_id: str,
        feature_outputs: Dict[str, Any],
    ) -> "UnifiedEventObjectGraph":
        graph = cls(video_id=video_id)

        # 1. Events from Feature 01 / Feature 02
        f01 = feature_outputs.get("01", {})
        for ev in f01.get("timeline", []):
            graph.add_node(
                UnifiedGraphNode(
                    node_id=ev["event_id"],
                    node_type="event",
                    label=ev.get("description", ev["event_id"]),
                    start_seconds=ev.get("start_seconds"),
                    end_seconds=ev.get("end_seconds"),
                    source_features=["01"],
                    metadata={"top_action": ev.get("top_action")},
                )
            )

        # 2. Temporal relation edges from Feature 02 / Feature 04
        f02 = feature_outputs.get("02", {})
        f02_graph = f02.get("temporal_relation_graph", {})
        for ev in f02_graph.get("events", []):
            graph.add_node(
                UnifiedGraphNode(
                    node_id=ev["event_id"],
                    node_type="event",
                    label=ev.get("description", ev["event_id"]),
                    start_seconds=ev.get("start_seconds"),
                    end_seconds=ev.get("end_seconds"),
                    source_features=["02"],
                )
            )
        rel_map = {
            "BEFORE": UnifiedGraphRelation.BEFORE,
            "AFTER": UnifiedGraphRelation.AFTER,
            "OVERLAPS": UnifiedGraphRelation.OVERLAPS,
            "CO_OCCURS": UnifiedGraphRelation.OVERLAPS,
            "INTERACTS": UnifiedGraphRelation.INTERACTION_CANDIDATE,
        }
        for e in f02_graph.get("edges", []):
            mapped = rel_map.get(e.get("relation", ""))
            if mapped is not None:
                graph.add_edge(
                    UnifiedGraphEdge(
                        source_id=e["source_event_id"],
                        target_id=e["target_event_id"],
                        relation=mapped,
                        is_verified=False,
                        confidence=float(e.get("confidence", 0.5)),
                        source_feature="02",
                    )
                )

        # 3. Objects & Tracks from Feature 05
        f05 = feature_outputs.get("05", {})
        for tr in f05.get("tracks", []):
            tid = tr["track_id"]
            oid = f"obj_{tr['object_class']}"
            graph.add_node(
                UnifiedGraphNode(
                    node_id=oid,
                    node_type="actor" if tr.get("super_category") == "person" else "object",
                    label=tr["object_class"],
                    source_features=["05"],
                )
            )
            graph.add_node(
                UnifiedGraphNode(
                    node_id=tid,
                    node_type="track",
                    label=f"{tr['object_class']} ({tid})",
                    start_seconds=tr.get("first_timestamp"),
                    end_seconds=tr.get("last_timestamp"),
                    source_features=["05"],
                )
            )
            graph.add_edge(
                UnifiedGraphEdge(
                    source_id=oid,
                    target_id=tid,
                    relation=UnifiedGraphRelation.TRACKED_AS,
                    is_verified=False,
                    confidence=float(tr.get("track_confidence", 0.5)),
                    source_feature="05",
                )
            )

        # 4. Event-Object Grounding from Feature 06
        f06 = feature_outputs.get("06", {})
        gnd_rel_map = {
            "PRESENT_DURING_EVENT": UnifiedGraphRelation.PARTICIPATES_IN,
            "SPATIALLY_ASSOCIATED": UnifiedGraphRelation.ASSOCIATED_WITH,
            "INTERACTION_CANDIDATE": UnifiedGraphRelation.INTERACTION_CANDIDATE,
        }
        for lk in f06.get("links", []):
            tid = lk["track_id"]
            ev_id = lk["event_id"]
            graph.add_node(
                UnifiedGraphNode(
                    node_id=tid,
                    node_type="track",
                    label=f"{lk['object_class']} ({tid})",
                    source_features=["06"],
                )
            )
            graph.add_node(
                UnifiedGraphNode(
                    node_id=ev_id,
                    node_type="event",
                    label=ev_id,
                    start_seconds=lk.get("event_start_seconds"),
                    end_seconds=lk.get("event_end_seconds"),
                    source_features=["06"],
                )
            )
            rel = gnd_rel_map.get(lk.get("grounding_level", ""), UnifiedGraphRelation.PARTICIPATES_IN)
            graph.add_edge(
                UnifiedGraphEdge(
                    source_id=tid,
                    target_id=ev_id,
                    relation=rel,
                    is_verified=False,
                    confidence=float(lk.get("confidence", 0.5)),
                    source_feature="06",
                )
            )

        # 5. Supporting / Contradictory evidence links from Feature 10 HDEAP
        f10 = feature_outputs.get("10", {})
        for sup in f10.get("supporting_evidence", []):
            ev_node_id = sup["evidence_id"]
            graph.add_node(
                UnifiedGraphNode(
                    node_id=ev_node_id,
                    node_type="evidence",
                    label=f"HDEAP support [{sup['start_seconds']:.1f}s-{sup['end_seconds']:.1f}s]",
                    start_seconds=sup["start_seconds"],
                    end_seconds=sup["end_seconds"],
                    source_features=["10"],
                )
            )
            graph.add_edge(
                UnifiedGraphEdge(
                    source_id=ev_node_id,
                    target_id="hypothesis_target",
                    relation=UnifiedGraphRelation.SUPPORTS,
                    is_verified=not bool(sup.get("requires_human_verification", True)),
                    confidence=float(sup.get("confidence", 0.5)),
                    source_feature="10",
                )
            )
        for vc in f10.get("verified_contradictions", []):
            ev_node_id = vc["evidence_id"]
            graph.add_node(
                UnifiedGraphNode(
                    node_id=ev_node_id,
                    node_type="evidence",
                    label=f"Verified contradiction [{vc['start_seconds']:.1f}s-{vc['end_seconds']:.1f}s]",
                    start_seconds=vc["start_seconds"],
                    end_seconds=vc["end_seconds"],
                    source_features=["10"],
                )
            )
            graph.add_edge(
                UnifiedGraphEdge(
                    source_id=ev_node_id,
                    target_id="hypothesis_target",
                    relation=UnifiedGraphRelation.CONTRADICTS,
                    is_verified=True,
                    confidence=float(vc.get("confidence", 0.8)),
                    source_feature="10",
                )
            )

        return graph

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "num_nodes": len(self.nodes),
            "num_edges": len(self.edges),
            "nodes": [n.model_dump() for n in self.nodes.values()],
            "edges": [e.model_dump() for e in self.edges],
        }
