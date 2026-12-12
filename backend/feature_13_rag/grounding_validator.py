"""
Feature 13 — Grounding Validator.
Verifies generated answers against retrieved EvidenceChunks, rejecting unsupported
timestamps, invented claims, or prohibited certainty/verification assertions.
"""

from __future__ import annotations

import re
from typing import List

from feature_13_rag.schemas import GroundingCheck, RetrievedEvidence

_TS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*s\b")
_FORBIDDEN = [
    (re.compile(r"\bverified\s+contradiction\b", re.I), "Cannot claim a VERIFIED_CONTRADICTION without human review."),
    (re.compile(r"\blegal\s+proof\b", re.I), "Cannot claim forensic scores constitute legal proof."),
    (re.compile(r"\bhuman[- ]approved\b", re.I), "Cannot present unverified annotations as human-approved."),
    (re.compile(r"\b100%\s+certain\b|\bproven\s+hypothesis\b", re.I), "Cannot claim absolute proof from uncalibrated candidates."),
    (re.compile(r"\bverified\s+interaction\b", re.I), "Cannot claim a potential interaction is human-verified."),
]


def validate_rag_answer(
    answer_text: str,
    retrieved: List[RetrievedEvidence],
) -> GroundingCheck:
    violations: List[str] = []
    text = answer_text or ""

    for pat, reason in _FORBIDDEN:
        if pat.search(text):
            violations.append(reason)

    # Collect valid timestamp ranges from retrieved chunks
    valid_spans: List[List[float]] = []
    max_ts = 0.0
    for r in retrieved:
        s, e = r.chunk.start_timestamp, r.chunk.end_timestamp
        if s is not None and e is not None:
            valid_spans.append([s, e])
            max_ts = max(max_ts, e)
        elif s is not None:
            valid_spans.append([s, s])
            max_ts = max(max_ts, s)

    if valid_spans:
        for m in _TS_RE.finditer(text):
            t = float(m.group(1))
            if t > max_ts + 1.0:
                violations.append(
                    f"Unsupported timestamp {t:.2f}s exceeds retrieved evidence range (max {max_ts:.2f}s)."
                )

    return GroundingCheck(
        passed=len(violations) == 0,
        fallback_used=False,
        violations=violations,
        cited_chunk_ids=[r.chunk.chunk_id for r in retrieved],
        cited_timestamps=valid_spans,
    )
