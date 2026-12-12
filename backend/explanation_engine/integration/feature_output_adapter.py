"""Adapter transforming Phase 6/6.5 feature_outputs into the Part 6 evidence packet."""

from __future__ import annotations

from typing import Any, Dict, Optional

from grounding.evidence_normalizer import normalize_evidence_packet


def adapt_scenemindx_outputs(
    orchestrator_envelope: Dict[str, Any],
    user_query: str,
    response_language: str = "en",
    video_id: Optional[str] = None,
) -> Dict[str, Any]:
    return normalize_evidence_packet(
        raw_payload=orchestrator_envelope,
        user_query=user_query,
        response_language=response_language,
        video_id_override=video_id,
    )
