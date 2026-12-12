"""Bilingual & Banglish language detection and natural script control."""

from __future__ import annotations

import json
import re
from typing import Optional

from config.settings import ENGINE_ROOT

_BENGALI_UNICODE_RE = re.compile(r"[\u0980-\u09FF]")
_CFG = json.loads((ENGINE_ROOT / "config" / "language_config.json").read_text(encoding="utf-8"))
_BANGLISH_MARKERS = set(_CFG["script_detection"]["banglish_markers"])


def detect_query_language(
    query: str,
    explicit_language: Optional[str] = None,
) -> dict:
    """
    Detect English, Bengali (Unicode), or Banglish (Romanized Bengali).
    Banglish defaults to natural Bengali script response unless explicit 'en' is set.
    """
    if explicit_language in {"en", "bn"}:
        return {
            "detected_input_style": explicit_language,
            "response_language": explicit_language,
            "explicit_override": True,
        }

    q = (query or "").strip()
    if _BENGALI_UNICODE_RE.search(q):
        return {
            "detected_input_style": "bn",
            "response_language": "bn",
            "explicit_override": False,
        }

    tokens = set(re.findall(r"[a-z]+", q.lower()))
    hits = tokens & _BANGLISH_MARKERS
    # Require >=2 Banglish markers (or specific unambiguous markers) to avoid English false positives
    strong_banglish = {"hocche", "hoyeche", "ghoteche", "kothay", "kokhon", "videote", "bujhao", "bakkhya", "somporko", "tarpor", "manush", "kivabe", "keno"}
    if len(hits) >= 2 or bool(tokens & strong_banglish):
        return {
            "detected_input_style": "banglish",
            "response_language": "bn",
            "explicit_override": False,
        }

    return {
        "detected_input_style": "en",
        "response_language": "en",
        "explicit_override": False,
    }
