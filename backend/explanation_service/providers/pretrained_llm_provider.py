"""
Optional external OpenAI-compatible text-only LLM API provider for Explanation Engine.
Never downloads weights automatically and never touches the local 8 GB GPU.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict, Optional

from explanation_service.prompt_templates import SYSTEM_GROUNDING_PROMPT, build_llm_user_prompt
from explanation_service.providers.base_provider import BaseExplanationProvider
from explanation_service.schemas import ExplanationLanguage, ExplanationMode


class ExternalAPIExplanationProvider(BaseExplanationProvider):
    """Uses an external text-only instruction LLM API ONLY when env credentials are set."""

    def __init__(self) -> None:
        self.api_url = os.environ.get("SCENEMINDX_EXPLAIN_API_URL", "").strip()
        self.api_key = os.environ.get("SCENEMINDX_EXPLAIN_API_KEY", "").strip()
        self.model = os.environ.get("SCENEMINDX_EXPLAIN_MODEL", "gpt-4o-mini").strip()

    @property
    def provider_name(self) -> str:
        return f"external_api:{self.model}"

    def is_available(self) -> bool:
        return bool(self.api_url and self.api_key)

    def generate_sections(
        self,
        payload: Dict[str, Any],
        question: Optional[str],
        language: ExplanationLanguage,
        mode: ExplanationMode,
    ) -> Optional[Dict[str, Any]]:
        if not self.is_available():
            return None
        body = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_GROUNDING_PROMPT},
                {
                    "role": "user",
                    "content": build_llm_user_prompt(payload, question, language, mode),
                },
            ],
        }
        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            content = raw["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            if isinstance(parsed, dict) and "quick_summary" in parsed:
                return parsed
        except Exception:
            return None
        return None
