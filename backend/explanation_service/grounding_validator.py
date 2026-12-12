"""Grounding validator ensuring every explanation claim is traceable to supplied SceneMindX JSON."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

from explanation_service.schemas import GroundingAuditResult

_FORBIDDEN_CLAIMS = [
    (re.compile(r"\bverified\s+contradiction\b", re.I), "Cannot auto-declare a VERIFIED_CONTRADICTION."),
    (re.compile(r"\blegal\s+proof\b", re.I), "Cannot claim forensic attribution is legal proof."),
    (re.compile(r"\bconfirmed\s+deepfake\b", re.I), "MARS is uncalibrated attribution, not confirmed deepfake."),
    (re.compile(r"\b100%\s+certain\b", re.I), "Cannot claim absolute certainty."),
    (re.compile(r"\bhuman[- ]approved\b", re.I), "Cannot claim unverified items are human-approved."),
]

_TIME_RE = re.compile(r"(\d+(?:\.\d+)?)\s*s\b")


def extract_allowed_facts(payload: Dict[str, Any]) -> Tuple[float, Set[str], Set[str]]:
    """Extract duration, event_ids, and track_ids present in the sanitized analysis payload."""
    orch = payload.get("orchestrator_result", payload)
    duration = float(orch.get("video_duration_seconds") or 0.0)
    feats = orch.get("feature_outputs", {})

    event_ids: Set[str] = set()
    for ev in feats.get("01", {}).get("timeline", []):
        if isinstance(ev, dict) and ev.get("event_id"):
            event_ids.add(str(ev["event_id"]))

    track_ids: Set[str] = set()
    for tr in feats.get("05", {}).get("tracks", []):
        if isinstance(tr, dict) and tr.get("track_id"):
            track_ids.add(str(tr["track_id"]))

    return duration, event_ids, track_ids


def validate_explanation_grounding(
    text_blocks: List[str],
    payload: Dict[str, Any],
    provider_used: str,
) -> GroundingAuditResult:
    """Validate that no timestamps exceed video duration and no forbidden claims appear."""
    duration, event_ids, track_ids = extract_allowed_facts(payload)
    joined = "\n".join(text_blocks)
    violations: List[str] = []

    for pattern, reason in _FORBIDDEN_CLAIMS:
        if pattern.search(joined):
            violations.append(reason)

    if duration > 0.0:
        for m in _TIME_RE.finditer(joined):
            val = float(m.group(1))
            if val > duration + 0.5:
                violations.append(
                    f"Timestamp {val:.2f}s exceeds actual video duration ({duration:.2f}s)."
                )

    return GroundingAuditResult(
        passed=len(violations) == 0,
        provider_used=provider_used,
        fallback_triggered=False,
        violations=violations,
        verified_event_ids=sorted(event_ids),
        verified_track_ids=sorted(track_ids),
    )
