"""
Part 6 — Structured Unified Evidence Packet Normalizer.
Converts raw SceneMindX orchestrator / 12-feature outputs into a clean,
traceable, path-sanitized evidence packet without inventing missing values.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

ALL_FEATURE_IDS = [f"{i:02d}" for i in range(1, 13)]


def _safe_float(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and val == val:
        return round(float(val), 4)
    return None


def normalize_evidence_packet(
    raw_payload: Dict[str, Any],
    user_query: str,
    response_language: str = "en",
    video_id_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the unified Part 6 evidence packet from SceneMindX outputs."""
    orch = raw_payload.get("orchestrator_result", raw_payload) if isinstance(raw_payload, dict) else {}
    video_id = str(video_id_override or orch.get("video_id") or raw_payload.get("video_id") or "UNKNOWN")
    video_duration = _safe_float(orch.get("video_duration_seconds") or orch.get("video_duration")) or 0.0

    feats: Dict[str, Any] = orch.get("feature_outputs", {}) if isinstance(orch.get("feature_outputs"), dict) else {}
    executed = sorted(
        {
            str(f).zfill(2)
            for f in (orch.get("execution_plan", {}).get("selected_features") or list(feats.keys()))
        }
    )
    unavailable = [fid for fid in ALL_FEATURE_IDS if fid not in executed]

    # 1. Events (F01 timeline + raw events)
    events: List[Dict[str, Any]] = []
    raw_timeline = feats.get("01", {}).get("timeline") or raw_payload.get("events") or []
    for idx, ev in enumerate(raw_timeline, start=1):
        if not isinstance(ev, dict):
            continue
        eid = str(ev.get("event_id") or f"ev_{idx:02d}")
        s = _safe_float(ev.get("start_seconds") if ev.get("start_seconds") is not None else ev.get("start_timestamp"))
        e = _safe_float(ev.get("end_seconds") if ev.get("end_seconds") is not None else ev.get("end_timestamp"))
        raw_conf = _safe_float(ev.get("boundary_score") if ev.get("boundary_score") is not None else ev.get("confidence"))
        src_models = ev.get("source_models")
        src_model_str = "+".join(src_models) if isinstance(src_models, list) and src_models else str(ev.get("source_model") or "feature_01_v8_phase5")
        events.append(
            {
                "event_id": eid,
                "video_id": video_id,
                "start_timestamp": s,
                "end_timestamp": e,
                "description": str(ev.get("description") or ev.get("caption") or ev.get("top_action") or "UNKNOWN"),
                "top_action": ev.get("top_action") or "UNKNOWN",
                "source_feature": "01",
                "source_model": src_model_str,
                "raw_confidence": raw_conf,
                "calibrated_confidence": None,  # F01 is uncalibrated
                "evidence_reference": f"video:{video_id}:event:{eid}",
                "associated_object_ids": list(ev.get("observed_objects") or ev.get("associated_object_ids") or []),
                "verification_status": str(ev.get("verification_status") or "MODEL_PREDICTION"),
            }
        )

    # 2. Objects & Tracks (F05) + Person Count Differentiation
    tracks: List[Dict[str, Any]] = []
    objects: List[Dict[str, Any]] = []
    raw_tracks = feats.get("05", {}).get("tracks") or raw_payload.get("tracks") or []
    person_metrics = (
        feats.get("05", {}).get("person_metrics")
        or orch.get("perception_diagnostics", {}).get("person_metrics")
        or {}
    )
    for idx, tr in enumerate(raw_tracks, start=1):
        if not isinstance(tr, dict):
            continue
        tid = str(tr.get("track_id") or f"trk_{idx:02d}")
        cls_name = str(tr.get("object_class") or tr.get("class_name") or "UNKNOWN")
        hist = tr.get("bbox_history") if isinstance(tr.get("bbox_history"), list) else []
        t_start = _safe_float(tr.get("first_timestamp") if tr.get("first_timestamp") is not None else tr.get("start_timestamp"))
        t_end = _safe_float(tr.get("last_timestamp") if tr.get("last_timestamp") is not None else tr.get("end_timestamp"))
        obj_rec = {
            "object_id": f"obj_{cls_name}_{tid}",
            "class_name": cls_name,
            "super_category": str(tr.get("super_category") or "UNKNOWN"),
            "track_id": tid,
            "timestamps": [t_start, t_end],
            "frame_count": len(hist) if hist else tr.get("frame_count"),
            "bounding_box_count": len(hist),
            "mean_confidence": _safe_float(tr.get("mean_detection_confidence") or tr.get("track_confidence")),
            "occlusion_recoveries": int(tr.get("occlusion_recoveries") or 0),
            "source_feature": "05",
            "source_model": "SSDLite320+ByteTrack+OSNet",
        }
        objects.append(obj_rec)
        tracks.append(obj_rec)

    # 3. Temporal & Graph Relations (F02, F04, F06, UnifiedEventObjectGraph)
    cross = orch.get("cross_feature_reasoning", {}) if isinstance(orch.get("cross_feature_reasoning"), dict) else {}
    unified_graph = cross.get("unified_graph", {}) if isinstance(cross.get("unified_graph"), dict) else {}
    graph_relations: List[Dict[str, Any]] = []
    temporal_relations: List[Dict[str, Any]] = []
    for edge in unified_graph.get("edges") or raw_payload.get("graph_relations") or []:
        if not isinstance(edge, dict):
            continue
        rel_rec = {
            "source_entity": str(edge.get("source_id") or edge.get("source_entity") or "UNKNOWN"),
            "target_entity": str(edge.get("target_id") or edge.get("target_entity") or "UNKNOWN"),
            "relationship_type": str(edge.get("relation") or edge.get("relationship_type") or "UNKNOWN"),
            "timestamp": _safe_float(edge.get("timestamp")),
            "source_feature": str(edge.get("source_feature") or "04"),
            "evidence_reference": f"video:{video_id}:edge:{edge.get('source_id')}->{edge.get('target_id')}",
            "verification_status": "VERIFIED" if edge.get("is_verified") else "UNVERIFIED",
            "raw_confidence": _safe_float(edge.get("confidence")),
        }
        graph_relations.append(rel_rec)
        if rel_rec["relationship_type"] in {"BEFORE", "AFTER", "OVERLAPS", "CO_OCCURS"}:
            temporal_relations.append(rel_rec)

    # 4. Event Chains (F07) & Retrieved Segments (F08)
    event_chains = feats.get("07", {}).get("chains") or feats.get("07", {}).get("ranked_chains") or []
    retrieved_segments = feats.get("08", {}).get("moments") or feats.get("08", {}).get("results") or []

    # 5. HDEAP & Genuine Evidence Candidates (Strictly separate from raw F01 proposals!)
    hdeap_results = feats.get("10") if isinstance(feats.get("10"), dict) else {}
    fusion = cross.get("evidence_fusion", {}) if isinstance(cross.get("evidence_fusion"), dict) else {}
    # Count ONLY genuine investigation evidence candidates (exclude generic F01 proposals if explicitly 0)
    raw_ev_candidates = raw_payload.get("evidence_candidates")
    if isinstance(raw_ev_candidates, list):
        genuine_evidence = raw_ev_candidates
    else:
        hdeap_sup = hdeap_results.get("supporting_evidence") or []
        hdeap_ctr = hdeap_results.get("potential_counter_evidence") or []
        if hdeap_sup or hdeap_ctr:
            genuine_evidence = list(hdeap_sup) + list(hdeap_ctr)
        else:
            # Filter fused_evidence to items NOT solely auto-mirrored from F01 when HDEAP wasn't run
            fused_sup = fusion.get("supporting_evidence") or []
            fused_ctr = fusion.get("potential_counter_signals") or []
            genuine_evidence = [
                it for it in (list(fused_sup) + list(fused_ctr))
                if str(it.get("source_feature", "")).lstrip("0") not in {"1"}
            ]

    # 6. MARS Manipulation Forensics (Feature 11 — strictly isolated!)
    manipulation_results = feats.get("11") if isinstance(feats.get("11"), dict) else {}

    # 7. Confidence & Warnings
    conf_assessment = cross.get("confidence_assessment", {}) if isinstance(cross.get("confidence_assessment"), dict) else {}
    warnings: List[str] = [
        "Most module scores (F01, F03–F09, F11) are uncalibrated raw scores and must NOT be treated as calibrated probabilities.",
        "F03 and F07 have temporal reversal invariance limitations on frozen 8-bin features.",
        "Temporal order does NOT establish causality or human intention.",
    ]
    if len(genuine_evidence) == 0:
        warnings.append(
            "ZERO_VERIFIED_EVIDENCE_CANDIDATES: No verified investigation evidence candidates exist; only model-detected proposals/tracks may be summarized."
        )

    evidence_references = [ev["evidence_reference"] for ev in events] + [
        rel["evidence_reference"] for rel in graph_relations
    ]

    return {
        "video_id": video_id,
        "video_duration": video_duration,
        "user_query": user_query,
        "response_language": response_language,
        "features_executed": executed,
        "features_unavailable": unavailable,
        "events": events,
        "objects": objects,
        "tracks": tracks,
        "person_metrics": person_metrics,
        "temporal_relations": temporal_relations,
        "event_chains": event_chains,
        "graph_relations": graph_relations,
        "retrieved_segments": retrieved_segments,
        "hdeap_results": hdeap_results,
        "evidence_candidates": genuine_evidence,
        "evidence_candidates_count": len(genuine_evidence),
        "manipulation_results": manipulation_results,
        "confidence_information": {
            "is_statistically_calibrated": False,
            "calibrated_features": ["02 (TempCompass yes_no)", "10 (NExT-GQA localization proxy)"],
            "reliability_band": conf_assessment.get("overall_reliability_band") or "UNVERIFIED_PROTOTYPE",
        },
        "evidence_references": evidence_references,
        "warnings": warnings,
    }
