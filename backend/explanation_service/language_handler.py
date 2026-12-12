"""Bilingual (English & Bengali) language helper for SceneMindX Explanation Engine."""

from __future__ import annotations

import re
from explanation_service.schemas import ExplanationLanguage

_BENGALI_RE = re.compile(r"[\u0980-\u09FF]")


def resolve_language(requested: ExplanationLanguage, question: str | None = None) -> ExplanationLanguage:
    if requested == ExplanationLanguage.BN:
        return ExplanationLanguage.BN
    if question and _BENGALI_RE.search(question):
        return ExplanationLanguage.BN
    return ExplanationLanguage.EN


def fmt_span(start: float | None, end: float | None, lang: ExplanationLanguage) -> str:
    if start is None or end is None:
        return "সময়সীমা অনুপলব্ধ" if lang == ExplanationLanguage.BN else "Timestamp unavailable"
    return f"{start:.2f}s–{end:.2f}s"
