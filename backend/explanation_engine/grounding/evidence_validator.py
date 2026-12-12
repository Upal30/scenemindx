"""
Part 10 — Evidence Validator & Critical Zero-Evidence Status Guard.
Enforces strict separation between model-detected proposals and verified evidence.
"""

from __future__ import annotations

from typing import Any, Dict, List


def determine_honest_evidence_status(packet: Dict[str, Any]) -> str:
    """
    Critical Rule: If evidence_candidates_count == 0, NEVER return
    SUPPORTED_CANDIDATE_EVIDENCE.
    """
    ev_count = int(packet.get("evidence_candidates_count") or 0)
    hdeap = packet.get("hdeap_results") or {}
    events = packet.get("events") or []

    if ev_count == 0:
        if events:
            return "MODEL_PROPOSALS_ONLY_NO_VERIFIED_EVIDENCE"
        return "INSUFFICIENT_EVIDENCE"

    verdict = str(hdeap.get("final_verdict") or hdeap.get("verdict") or "").upper()
    if verdict in {"SUPPORTED_CANDIDATE_EVIDENCE", "CONTESTED", "INSUFFICIENT_EVIDENCE"}:
        return verdict
    return "CANDIDATE_EVIDENCE_UNVERIFIED"


def validate_evidence_packet(packet: Dict[str, Any]) -> Dict[str, Any]:
    """Validate video identity, timestamps, and references in a normalized packet."""
    issues: List[str] = []
    vid = packet.get("video_id")
    dur = float(packet.get("video_duration") or 0.0)

    for ev in packet.get("events", []):
        if ev.get("video_id") and vid and ev["video_id"] != vid:
            issues.append(f"Cross-video contamination in event {ev.get('event_id')}.")
        s, e = ev.get("start_timestamp"), ev.get("end_timestamp")
        if s is not None and e is not None and e < s:
            issues.append(f"Inverted event interval in {ev.get('event_id')}: {s} > {e}.")
        if dur > 0 and e is not None and e > dur + 1.0:
            issues.append(f"Event {ev.get('event_id')} end {e}s exceeds duration {dur}s.")

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "honest_evidence_status": determine_honest_evidence_status(packet),
    }
