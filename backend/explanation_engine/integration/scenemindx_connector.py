"""Connector bridging SceneMindX_Enhanced backend to the independent SceneMindX_Explanation_Engine."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

ENGINE_ROOT = Path(__file__).resolve().parents[1]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from core.explanation_engine import SceneMindXExplanationEngine


class SceneMindXConnector:
    """Thread-safe adapter exposing SceneMindXExplanationEngine to Phase 7 backend without circular imports."""

    def __init__(self, prefer_provider: str = "auto", auto_unload_gpu: bool = True) -> None:
        self.engine = SceneMindXExplanationEngine(
            prefer_provider=prefer_provider,
            auto_unload_gpu=auto_unload_gpu,
        )

    def generate_for_video(
        self,
        analysis_payload: Dict[str, Any],
        user_query: str,
        session_id: str,
        video_id: Optional[str] = None,
        explicit_language: Optional[str] = None,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        return self.engine.explain(
            raw_analysis_payload=analysis_payload,
            user_query=user_query,
            session_id=session_id,
            video_id=video_id,
            explicit_language=explicit_language,
            use_llm=use_llm,
        )

    def unload(self) -> Dict[str, Any]:
        return self.engine.unload_model()

    def health(self) -> Dict[str, Any]:
        inv = self.engine.registry.inventory()
        return {
            "independent_service": True,
            "active_preferred_provider": inv["active_preferred_provider"],
            "model_loaded_in_vram": self.engine.loader.is_loaded,
            "gpu_telemetry": self.engine.loader.last_telemetry(),
            "providers": inv["providers"],
        }
