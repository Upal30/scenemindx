"""
Part 10 Stage B — Deterministic Claim Verifier.
Inspects LLM-generated explanations against the normalized evidence packet and
rejects or rewrites unsupported claims, out-of-range timestamps, or false certainty.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from grounding.evidence_validator import determine_honest_evidence_status
from grounding.timestamp_validator import validate_timestamps_in_text

_FORBIDDEN_PATTERNS = [
    (re.compile(r"\bverified\s+contradiction\b", re.I), "Cannot auto-declare VERIFIED_CONTRADICTION."),
    (re.compile(r"\blegal\s+proof\b", re.I), "Cannot claim forensic score is legal proof."),
    (re.compile(r"\bconfirmed\s+(?:ai\s+)?manipulation\b|\bconfirmed\s+deepfake\b", re.I), "MARS is uncalibrated attribution, not confirmed manipulation."),
    (re.compile(r"\b100%\s+certain\b|\bproves\s+causality\b", re.I), "Cannot claim absolute certainty or causality from temporal order."),
    (re.compile(r"\bhuman[- ]approved\b", re.I), "Cannot label unverified annotations as human-approved."),
]

_SUPPORTED_EVIDENCE_CLAIM_RE = re.compile(
    r"\bSUPPORTED_CANDIDATE_EVIDENCE\b|\bverified\s+supporting\s+evidence\b", re.I
)


def verify_explanation_claims(
    response_dict: Dict[str, Any],
    packet: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate generated response JSON against actual SceneMindX evidence packet."""
    violations: List[str] = []
    text_parts: List[str] = [
        str(response_dict.get("direct_answer") or ""),
        str(response_dict.get("summary") or ""),
        *[str(x) for x in (response_dict.get("key_observations") or [])],
        *[str(x) for x in (response_dict.get("timeline_explanation") or [])],
        *[str(x) for x in (response_dict.get("event_relationships") or [])],
        *[str(x) for x in (response_dict.get("object_explanation") or [])],
    ]
    joined = "\n".join(text_parts)

    # 1. Timestamp bounds check
    ts_check = validate_timestamps_in_text(joined, float(packet.get("video_duration") or 0.0))
    if not ts_check["valid"]:
        violations.append(
            f"Out-of-range timestamps detected: {ts_check['invalid_timestamps']} (duration={ts_check['video_duration']}s)."
        )

    # 2. Forbidden certainty/forensic/contradiction claims
    for pat, msg in _FORBIDDEN_PATTERNS:
        if pat.search(joined):
            violations.append(msg)

    # 3. Critical Zero-Evidence Rule
    ev_count = int(packet.get("evidence_candidates_count") or 0)
    if ev_count == 0 and _SUPPORTED_EVIDENCE_CLAIM_RE.search(joined):
        violations.append(
            "Zero evidence candidates exist, yet response claimed SUPPORTED_CANDIDATE_EVIDENCE / verified supporting evidence."
        )

    # Enforce honest evidence_status unconditionally
    honest_status = determine_honest_evidence_status(packet)
    response_dict["evidence_status"] = honest_status

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "timestamp_audit": ts_check,
        "honest_evidence_status": honest_status,
    }
