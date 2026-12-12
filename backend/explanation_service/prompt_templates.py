"""Prompt templates for optional external/CPU text-only LLM explanation providers."""

from __future__ import annotations

import json
from typing import Any, Dict

from explanation_service.schemas import ExplanationLanguage, ExplanationMode


SYSTEM_GROUNDING_PROMPT = """You are the independent SceneMindX Explanation Engine.
You receive sanitized structured JSON from SceneMindX's 12 video intelligence modules.
STRICT RULES:
1. Never invent timestamps, objects, relationships, or evidence not in the JSON.
2. Never treat uncalibrated raw scores as calibrated probabilities.
3. Never declare a VERIFIED_CONTRADICTION, legal proof, or human-approved status.
4. Keep MARS forensic attribution strictly separate from semantic event confidence.
5. Output valid JSON with keys: quick_summary, detailed_analysis (list[str]), why_generated (list[str]), confidence_and_uncertainty (list[str]), limitations (list[str]), suggested_followups (list[str]).
"""


def build_llm_user_prompt(
    payload: Dict[str, Any],
    question: str | None,
    language: ExplanationLanguage,
    mode: ExplanationMode,
) -> str:
    lang_name = "Bengali (বাংলা)" if language == ExplanationLanguage.BN else "English"
    compact_json = json.dumps(payload, ensure_ascii=False)[:6500]
    return (
        f"Language: {lang_name}\n"
        f"Mode: {mode.value}\n"
        f"User Question: {question or 'Explain all verified findings in this video.'}\n"
        f"Sanitized Analysis JSON:\n{compact_json}\n"
    )
