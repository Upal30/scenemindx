"""
Part 9 — Semantic & Temporal Duplicate Event Remover / Consolidator.

Prevents repeated nearly identical BLIP frame captions (e.g., 4 overlapping
"two motorcycles parked in front of a garage" proposals) from being narrated as
separate events, while strictly preserving genuinely distinct events (e.g.,
"unloading a truck") and keeping original proposal IDs for traceability.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

_STOPWORDS: Set[str] = {
    "a", "an", "the", "in", "on", "of", "at", "to", "is", "are", "was", "were",
    "with", "and", "or", "for", "from", "by", "this", "that", "there", "it",
    "front", "near", "some", "very", "seen", "video", "clip",
}


def _tokenize_caption(text: str) -> Set[str]:
    words = re.findall(r"[a-z0-9\u0980-\u09FF]+", (text or "").lower())
    return {w for w in words if len(w) > 1 and w not in _STOPWORDS}


def caption_jaccard(a: str, b: str) -> float:
    ta, tb = _tokenize_caption(a), _tokenize_caption(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def temporal_overlap_or_adjacent(
    a: Tuple[float | None, float | None],
    b: Tuple[float | None, float | None],
    adjacency_gap_sec: float = 1.5,
) -> bool:
    if a[0] is None or a[1] is None or b[0] is None or b[1] is None:
        return True
    inter = min(a[1], b[1]) - max(a[0], b[0])
    if inter >= -adjacency_gap_sec:
        return True
    return False


def deduplicate_events(
    events: List[Dict[str, Any]],
    similarity_threshold: float = 0.50,
    adjacency_gap_sec: float = 1.5,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Cluster semantically duplicate overlapping/adjacent event proposals into clean
    consolidated events while keeping distinct events separate and preserving IDs.
    """
    if not events:
        return [], {"input_count": 0, "consolidated_count": 0, "duplicates_merged": 0}

    # Sort chronologically by start_timestamp
    ordered = sorted(
        events,
        key=lambda e: (
            e.get("start_timestamp") if e.get("start_timestamp") is not None else 1e9,
            e.get("end_timestamp") if e.get("end_timestamp") is not None else 1e9,
        ),
    )

    clusters: List[List[Dict[str, Any]]] = []
    for ev in ordered:
        placed = False
        desc = str(ev.get("description") or "")
        span = (ev.get("start_timestamp"), ev.get("end_timestamp"))
        ev_objs = set(ev.get("associated_object_ids") or [])

        for cluster in clusters:
            rep = cluster[-1]
            rep_desc = str(rep.get("description") or "")
            rep_span = (rep.get("start_timestamp"), rep.get("end_timestamp"))
            rep_objs = set(rep.get("associated_object_ids") or [])

            sim = caption_jaccard(desc, rep_desc)
            near_time = temporal_overlap_or_adjacent(span, rep_span, adjacency_gap_sec)
            same_action = (
                ev.get("top_action")
                and ev.get("top_action") != "UNKNOWN"
                and ev.get("top_action") == rep.get("top_action")
            )
            obj_overlap = bool(ev_objs & rep_objs) if (ev_objs and rep_objs) else True

            # Merge ONLY if captions are semantically very similar AND temporally overlapping/adjacent
            if near_time and (sim >= similarity_threshold or (sim >= 0.40 and same_action and obj_overlap)):
                cluster.append(ev)
                placed = True
                break

        if not placed:
            clusters.append([ev])

    consolidated: List[Dict[str, Any]] = []
    for idx, cluster in enumerate(clusters, start=1):
        starts = [e["start_timestamp"] for e in cluster if e.get("start_timestamp") is not None]
        ends = [e["end_timestamp"] for e in cluster if e.get("end_timestamp") is not None]
        confs = [e["raw_confidence"] for e in cluster if e.get("raw_confidence") is not None]
        # Pick the richest (longest) description among duplicates
        best_ev = max(cluster, key=lambda e: len(str(e.get("description") or "")))
        merged_ids = [str(e.get("event_id")) for e in cluster]
        merged_objs = sorted({o for e in cluster for o in (e.get("associated_object_ids") or [])})

        consolidated.append(
            {
                "consolidated_id": f"ce_{idx:02d}",
                "event_id": merged_ids[0],
                "merged_event_ids": merged_ids,
                "merged_count": len(cluster),
                "video_id": best_ev.get("video_id"),
                "start_timestamp": min(starts) if starts else None,
                "end_timestamp": max(ends) if ends else None,
                "description": best_ev.get("description"),
                "top_action": best_ev.get("top_action"),
                "source_feature": best_ev.get("source_feature", "01"),
                "source_model": best_ev.get("source_model", "feature_01_v8_phase5"),
                "raw_confidence": max(confs) if confs else None,
                "calibrated_confidence": None,
                "associated_object_ids": merged_objs,
                "evidence_reference": best_ev.get("evidence_reference"),
                "verification_status": best_ev.get("verification_status", "MODEL_PREDICTION"),
            }
        )

    stats = {
        "input_count": len(events),
        "consolidated_count": len(consolidated),
        "duplicates_merged": len(events) - len(consolidated),
    }
    return consolidated, stats
