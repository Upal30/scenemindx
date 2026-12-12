"""Abstract provider interface for SceneMindX Explanation Engine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from explanation_service.schemas import ExplanationLanguage, ExplanationMode


class BaseExplanationProvider(ABC):
    """Pluggable text-only explanation provider (never modifies F01–F12 or GPU stages)."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider identifier."""

    @abstractmethod
    def is_available(self) -> bool:
        """Whether this provider can execute in the current environment."""

    @abstractmethod
    def generate_sections(
        self,
        payload: Dict[str, Any],
        question: Optional[str],
        language: ExplanationLanguage,
        mode: ExplanationMode,
    ) -> Optional[Dict[str, Any]]:
        """Return structured section dict or None to trigger deterministic fallback."""
