"""Model registry & availability audit for SceneMindX Independent Explanation Engine."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from config.settings import (
    ENGINE_ROOT,
    EXTERNAL_API_KEY,
    EXTERNAL_API_URL,
    HF_CACHE_DIR,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL_NAME,
    PRIMARY_MODEL_ID,
    configure_e_drive_caches,
)


def _check_hf_model_cached(model_id: str) -> Dict[str, Any]:
    folder_name = "models--" + model_id.replace("/", "--")
    repo_dir = HF_CACHE_DIR / folder_name
    if not repo_dir.exists():
        return {"cached": False, "snapshot_dir": None, "safetensors_count": 0}
    snaps = list((repo_dir / "snapshots").glob("*")) if (repo_dir / "snapshots").exists() else []
    for snap in snaps:
        st = list(snap.glob("*.safetensors"))
        if st:
            size_bytes = sum(f.stat().st_size for f in snap.rglob("*") if f.is_file())
            return {
                "cached": True,
                "snapshot_dir": str(snap),
                "safetensors_count": len(st),
                "size_gb": round(size_bytes / (1024**3), 3),
            }
    return {"cached": False, "snapshot_dir": None, "safetensors_count": 0}


def _check_ollama_available() -> Dict[str, Any]:
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", [])]
        return {
            "available": True,
            "models": models,
            "preferred_present": any(OLLAMA_MODEL_NAME in m for m in models),
        }
    except Exception:
        return {"available": False, "models": [], "preferred_present": False}


class ExplanationModelRegistry:
    """Tracks independent explanation LLM providers without touching F01–F12 checkpoints."""

    def __init__(self) -> None:
        configure_e_drive_caches()
        cfg_path = ENGINE_ROOT / "models" / "model_config.json"
        self.config: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

    def inventory(self) -> Dict[str, Any]:
        hf_info = _check_hf_model_cached(PRIMARY_MODEL_ID)
        ollama_info = _check_ollama_available()
        external_ok = bool(EXTERNAL_API_URL and EXTERNAL_API_KEY)

        providers: List[Dict[str, Any]] = [
            {
                "name": "transformers_4bit",
                "model_id": PRIMARY_MODEL_ID,
                "license": "apache-2.0",
                "available": hf_info["cached"],
                "quantization": "4bit_nf4",
                "size_gb": hf_info.get("size_gb"),
                "safetensors_count": hf_info.get("safetensors_count", 0),
                "independent_of_f01_f12": True,
            },
            {
                "name": "ollama_cuda",
                "model_id": OLLAMA_MODEL_NAME,
                "available": ollama_info["available"] and ollama_info["preferred_present"],
                "installed_models": ollama_info["models"],
                "independent_of_f01_f12": True,
            },
            {
                "name": "external_api",
                "available": external_ok,
                "configured_via_env": external_ok,
            },
            {
                "name": "deterministic_grounded_fallback",
                "available": True,
                "purpose": "Graceful fallback when no LLM is loaded or claim verification rejects hallucination.",
            },
        ]
        active_preferred = next((p["name"] for p in providers if p["available"]), "deterministic_grounded_fallback")
        return {
            "independent_service": True,
            "original_qwen3_1_7b_untouched": True,
            "active_preferred_provider": active_preferred,
            "providers": providers,
            "config": self.config,
        }
