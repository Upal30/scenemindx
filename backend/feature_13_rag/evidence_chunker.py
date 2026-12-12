"""
Feature 13 — Evidence Chunker.

Converts actual structured SceneMindX F01–F12 orchestrator outputs into
traceable, deduplicated EvidenceChunk objects. Never invents missing timestamps
or metadata, and keeps F11 MARS forensic records strictly isolated (is_forensic=True).
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

from feature_13_rag.schemas import EvidenceChunk


def _safe_float(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and val == val:
        return round(float(val), 4)
    return None


def _make_chunk_id(video_id: str, feature_id: str, key: str) -> str:
    h = hashlib.sha256(f"{video_id}|{feature_id}|{key}".encode("utf-8")).hexdigest()[:12]
    return f"chk_{feature_id}_{h}"


def chunk_analysis_outputs(
    video_id: str,
    analysis_payload: Dict[str, Any],
    tenant_id: str = "default_tenant",
) -> List[EvidenceChunk]:
    """Extract retrievable EvidenceChunks from actual SceneMindX orchestrator outputs."""
    orch = (
        analysis_payload.get("orchestrator_result", analysis_payload)
        if isinstance(analysis_payload, dict)
        else {}
    )
    feats: Dict[str, Any] = orch.get("feature_outputs") or {}
    cross: Dict[str, Any] = orch.get("cross_feature_reasoning") or {}
    chunks: List[EvidenceChunk] = []

    # 1. F01 — Automatic Event Timeline proposals
    f01 = feats.get("01") or {}
    for idx, ev in enumerate(f01.get("timeline") or [], start=1):
        if not isinstance(ev, dict):
            continue
        eid = str(ev.get("event_id") or f"ev_{idx:02d}")
        s = _safe_float(ev.get("start_seconds") if ev.get("start_seconds") is not None else ev.get("start_sec"))
        e = _safe_float(ev.get("end_seconds") if ev.get("end_seconds") is not None else ev.get("end_sec"))
        desc = str(ev.get("description") or ev.get("caption") or ev.get("top_action") or "").strip()
        if not desc:
            continue
        objs = ev.get("observed_objects") or []
        obj_txt = f" Observed objects: {', '.join(str(o) for o in objs)}." if objs else ""
        action = ev.get("top_action")
        act_txt = f" Action cue: {action}." if action and action != "unclassified" else ""
        src_models = ev.get("source_models")
        prov = "+".join(src_models) if isinstance(src_models, list) and src_models else "feature_01_v8_phase5"
        chunks.append(
            EvidenceChunk(
                chunk_id=_make_chunk_id(video_id, "01", f"{eid}|{s}|{e}|{desc}"),
                video_id=video_id,
                tenant_id=tenant_id,
                feature_id="01",
                event_id=eid,
                object_id=str(objs[0]) if objs else None,
                start_timestamp=s,
                end_timestamp=e,
                description=f"Event {eid}: {desc}.{act_txt}{obj_txt}",
                caption=desc,
                evidence_category="MODEL_PROPOSAL",
                source_reference=f"video:{video_id}:feature:01:event:{eid}",
                raw_score=_safe_float(ev.get("boundary_score") if ev.get("boundary_score") is not None else ev.get("confidence")),
                calibration_status="UNCALIBRATED",
                verification_status="UNVERIFIED",
                model_provenance=prov,
                is_forensic=False,
            )
        )

    # 2b. F03 — Event Sequence Analysis (Experimental — reversal invariance disclosed)
    f03 = feats.get("03") or {}
    seq = f03.get("sequence_analysis") if isinstance(f03.get("sequence_analysis"), dict) else {}
    if seq:
        order = seq.get("chronological_order") or seq.get("ordered_event_ids") or []
        cons = _safe_float(seq.get("sequence_consistency_score") or seq.get("consistency_score"))
        gaps = seq.get("missing_event_gap_hypotheses") or seq.get("missing_event_gaps") or []
        desc = (
            f"Event Sequence Analysis (F03, EXPERIMENTAL): chronological order={order}, "
            f"consistency={cons}, missing-event gap hypotheses={len(gaps)}. "
            f"Note: temporal order does not establish causality; directional reversal sensitivity is limited."
        )
        chunks.append(
            EvidenceChunk(
                chunk_id=_make_chunk_id(video_id, "03", f"seq|{order}|{cons}"),
                video_id=video_id,
                tenant_id=tenant_id,
                feature_id="03",
                event_id=str(order[0]) if order else None,
                description=desc,
                evidence_category="MODEL_PROPOSAL",
                source_reference=f"video:{video_id}:feature:03:sequence",
                raw_score=cons,
                calibration_status="UNCALIBRATED",
                verification_status="UNVERIFIED",
                model_provenance="feature_03_v7_phase5_sequence",
                is_forensic=False,
            )
        )

    # 2. F05 — Object-Centric Temporal Memory (Tracks & Identity Hypotheses)
    f05 = feats.get("05") or {}
    for idx, tr in enumerate(f05.get("tracks") or [], start=1):
        if not isinstance(tr, dict):
            continue
        tid = str(tr.get("track_id") or f"trk_{idx:02d}")
        cls_name = str(tr.get("object_class") or tr.get("class_name") or "object")
        s = _safe_float(tr.get("first_timestamp") if tr.get("first_timestamp") is not None else tr.get("start_sec"))
        e = _safe_float(tr.get("last_timestamp") if tr.get("last_timestamp") is not None else tr.get("end_sec"))
        hist = tr.get("bbox_history") if isinstance(tr.get("bbox_history"), list) else []
        occ = int(tr.get("occlusion_recoveries") or 0)
        desc = (
            f"Tracked {cls_name} (track {tid}, category {tr.get('super_category', 'object')}) "
            f"across {len(hist)} frame observations with {occ} occlusion recoveries."
        )
        chunks.append(
            EvidenceChunk(
                chunk_id=_make_chunk_id(video_id, "05", f"{tid}|{cls_name}|{s}|{e}"),
                video_id=video_id,
                tenant_id=tenant_id,
                feature_id="05",
                object_id=f"obj_{cls_name}_{tid}",
                track_id=tid,
                start_timestamp=s,
                end_timestamp=e,
                description=desc,
                evidence_category="OBJECT_TRACK",
                source_reference=f"video:{video_id}:feature:05:track:{tid}",
                raw_score=_safe_float(tr.get("mean_detection_confidence") or tr.get("track_confidence")),
                calibration_status="UNCALIBRATED",
                verification_status="UNVERIFIED",
                model_provenance="SSDLite320+ByteTrack+OSNet_AIN",
                is_forensic=False,
            )
        )

    # 3. F02 / F04 / F06 / UnifiedEventObjectGraph relationships
    graph = cross.get("unified_graph") or {}
    for idx, edge in enumerate(graph.get("edges") or [], start=1):
        if not isinstance(edge, dict):
            continue
        src_id = str(edge.get("source_id") or "")
        tgt_id = str(edge.get("target_id") or "")
        rel = str(edge.get("relation") or "RELATED")
        fid = str(edge.get("source_feature") or "04").zfill(2)
        if not src_id or not tgt_id:
            continue
        desc = f"Graph relation ({rel}): {src_id} -> {tgt_id} (candidate relationship, not human-verified)."
        chunks.append(
            EvidenceChunk(
                chunk_id=_make_chunk_id(video_id, fid, f"{src_id}|{rel}|{tgt_id}"),
                video_id=video_id,
                tenant_id=tenant_id,
                feature_id=fid,
                event_id=src_id if src_id.startswith("ev") else (tgt_id if tgt_id.startswith("ev") else None),
                object_id=src_id if src_id.startswith(("obj", "trk")) else (tgt_id if tgt_id.startswith(("obj", "trk")) else None),
                relationship_type=rel,
                description=desc,
                evidence_category="GRAPH_RELATION",
                source_reference=f"video:{video_id}:feature:{fid}:edge:{src_id}->{tgt_id}",
                raw_score=_safe_float(edge.get("confidence")),
                calibration_status="CALIBRATED_F02_PROXY" if fid == "02" else "UNCALIBRATED",
                verification_status="VERIFIED" if edge.get("is_verified") else "UNVERIFIED",
                model_provenance=f"UnifiedEventObjectGraph_F{fid}",
                is_forensic=False,
            )
        )

    # 4. F06 — Event-to-Object Grounding Links
    f06 = feats.get("06") or {}
    for idx, lk in enumerate(f06.get("grounding_links") or f06.get("links") or [], start=1):
        if not isinstance(lk, dict):
            continue
        eid = str(lk.get("event_id") or f"ev_{idx:02d}")
        tid = str(lk.get("track_id") or lk.get("object_id") or f"trk_{idx:02d}")
        lvl = str(lk.get("grounding_level") or "INTERACTION_CANDIDATE")
        desc = f"Event-object grounding ({lvl}): object {tid} associated with event {eid} (unverified candidate)."
        chunks.append(
            EvidenceChunk(
                chunk_id=_make_chunk_id(video_id, "06", f"{eid}|{tid}|{lvl}"),
                video_id=video_id,
                tenant_id=tenant_id,
                feature_id="06",
                event_id=eid,
                object_id=tid,
                track_id=tid,
                start_timestamp=_safe_float(lk.get("start_seconds")),
                end_timestamp=_safe_float(lk.get("end_seconds")),
                relationship_type=lvl,
                description=desc,
                evidence_category="GRAPH_RELATION",
                source_reference=f"video:{video_id}:feature:06:link:{eid}:{tid}",
                raw_score=_safe_float(lk.get("score")),
                calibration_status="UNCALIBRATED",
                verification_status="UNVERIFIED",
                model_provenance="feature_06_v8_phase4_grounder",
                is_forensic=False,
            )
        )

    # 5. F07 — Event Chain Analysis
    f07 = feats.get("07") or {}
    for idx, ch in enumerate(f07.get("chains") or f07.get("ranked_chains") or [], start=1):
        if not isinstance(ch, dict):
            continue
        desc = str(ch.get("summary") or ch.get("description") or f"Event chain #{idx}")
        chunks.append(
            EvidenceChunk(
                chunk_id=_make_chunk_id(video_id, "07", f"chain_{idx}|{desc}"),
                video_id=video_id,
                tenant_id=tenant_id,
                feature_id="07",
                description=f"Event Chain #{idx}: {desc} (temporal succession only, not proven causality).",
                evidence_category="MODEL_PROPOSAL",
                source_reference=f"video:{video_id}:feature:07:chain:{idx}",
                raw_score=_safe_float(ch.get("score") or ch.get("confidence")),
                calibration_status="UNCALIBRATED",
                verification_status="UNVERIFIED",
                model_provenance="feature_07_v10_phase3_chain",
                is_forensic=False,
            )
        )

    # 5b. F08 — Event Replay (Retrieved Moment Segments)
    f08 = feats.get("08") or {}
    f08_moments = f08.get("retrieved_moments") or f08.get("moments") or f08.get("results") or []
    for idx, m in enumerate(f08_moments, start=1):
        if not isinstance(m, dict):
            continue
        s = _safe_float(m.get("start_seconds") if m.get("start_seconds") is not None else m.get("start_sec"))
        e = _safe_float(m.get("end_seconds") if m.get("end_seconds") is not None else m.get("end_sec"))
        caps = m.get("matched_captions") or []
        acts = m.get("matched_actions") or []
        objs = m.get("matched_objects") or []
        cap_txt = "; ".join(str(c) for c in caps[:2]) if caps else str(m.get("caption") or f"Replay moment #{idx}")
        desc = (
            f"Event Replay Moment #{m.get('rank', idx)} (F08): {cap_txt}."
            + (f" Actions: {', '.join(str(a) for a in acts[:2])}." if acts else "")
            + (f" Objects: {', '.join(str(o) for o in objs[:3])}." if objs else "")
        )
        chunks.append(
            EvidenceChunk(
                chunk_id=_make_chunk_id(video_id, "08", f"replay_{idx}|{s}|{e}|{cap_txt}"),
                video_id=video_id,
                tenant_id=tenant_id,
                feature_id="08",
                object_id=str(objs[0]) if objs else None,
                start_timestamp=s,
                end_timestamp=e,
                description=desc,
                caption=cap_txt,
                evidence_category="MODEL_PROPOSAL",
                source_reference=f"video:{video_id}:feature:08:moment:{idx}",
                raw_score=_safe_float(m.get("combined_score") or m.get("score")),
                calibration_status="UNCALIBRATED",
                verification_status="UNVERIFIED",
                model_provenance="feature_08_v8_phase5_replay",
                is_forensic=False,
            )
        )

    # 6. F10 — HDEAP Supporting & Potential Counter-Evidence
    f10 = feats.get("10") or {}
    for pol, key in [("SUPPORTING", "supporting_evidence"), ("POTENTIAL_COUNTER", "potential_counter_evidence")]:
        for idx, item in enumerate(f10.get(key) or [], start=1):
            if not isinstance(item, dict):
                continue
            s = _safe_float(item.get("start_seconds") if item.get("start_seconds") is not None else item.get("start_sec"))
            e = _safe_float(item.get("end_seconds") if item.get("end_seconds") is not None else item.get("end_sec"))
            desc = str(item.get("rationale") or item.get("caption") or item.get("description") or f"HDEAP {pol} item")
            chunks.append(
                EvidenceChunk(
                    chunk_id=_make_chunk_id(video_id, "10", f"{pol}|{s}|{e}|{desc}"),
                    video_id=video_id,
                    tenant_id=tenant_id,
                    feature_id="10",
                    start_timestamp=s,
                    end_timestamp=e,
                    description=f"HDEAP {pol} candidate: {desc}",
                    relationship_type=pol,
                    evidence_category="HDEAP_CANDIDATE",
                    source_reference=f"video:{video_id}:feature:10:{pol.lower()}:{idx}",
                    raw_score=_safe_float(item.get("score")),
                    calibration_status="CALIBRATED_PROXY_NEXTGQA",
                    verification_status="UNVERIFIED",
                    model_provenance="feature_10_hdeap_v10_phase2_v2",
                    is_forensic=False,
                )
            )

    # 7. F11 — MARS Partial AI Manipulation Forensics (STRICTLY ISOLATED: is_forensic=True)
    f11 = feats.get("11") or {}
    if isinstance(f11, dict) and (f11.get("fake_prob") is not None or f11.get("video_fake_probability") is not None):
        fp = _safe_float(f11.get("fake_prob") if f11.get("fake_prob") is not None else f11.get("video_fake_probability"))
        ivs = f11.get("suspicious_intervals") or []
        desc = (
            f"MARS Forensic Attribution (ISOLATED): raw video attribution score={fp} "
            f"with {len(ivs)} flagged interval(s). Uncalibrated attribution only, NOT legal proof."
        )
        chunks.append(
            EvidenceChunk(
                chunk_id=_make_chunk_id(video_id, "11", f"mars_video|{fp}|{len(ivs)}"),
                video_id=video_id,
                tenant_id=tenant_id,
                feature_id="11",
                description=desc,
                evidence_category="FORENSIC_ATTRIBUTION",
                source_reference=f"video:{video_id}:feature:11:mars_summary",
                raw_score=fp,
                calibration_status="UNCALIBRATED",
                verification_status="UNVERIFIED",
                model_provenance="feature_11_mars_fp16_onnx_v6",
                is_forensic=True,
            )
        )

    # Deduplicate by chunk_id preserving order
    seen = set()
    unique: List[EvidenceChunk] = []
    for c in chunks:
        if c.chunk_id not in seen:
            seen.add(c.chunk_id)
            unique.append(c)
    return unique
