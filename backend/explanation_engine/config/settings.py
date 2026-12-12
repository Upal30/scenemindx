"""
Portable cache & model configuration for SceneMindX Independent Explanation Engine.
Resolves all cache directories relative to SCENEMINDX_MODELS_DIR / SCENEMINDX_DATA_DIR.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(
    os.environ.get("SCENEMINDX_ROOT", str(ENGINE_ROOT.parents[1]))
).resolve()
MODELS_DIR = Path(
    os.environ.get("SCENEMINDX_MODELS_DIR", str(REPO_ROOT / "models"))
).resolve()
DATA_DIR = Path(
    os.environ.get("SCENEMINDX_DATA_DIR", str(REPO_ROOT / "data"))
).resolve()

E_CACHE_ROOT = Path(
    os.environ.get("SCENEMINDX_EXPLAIN_CACHE_ROOT", str(MODELS_DIR / "shared_pretrained"))
).resolve()
HF_CACHE_DIR = E_CACHE_ROOT / "hf_cache"
TORCH_CACHE_DIR = E_CACHE_ROOT / "torch_cache"
TMP_CACHE_DIR = DATA_DIR / "cache" / "tmp"


def configure_e_drive_caches() -> Dict[str, str]:
    """Point HuggingFace/Torch/temp caches to configured release directories."""
    for d in (HF_CACHE_DIR, TORCH_CACHE_DIR, TMP_CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    env_map = {
        "HF_HOME": str(HF_CACHE_DIR),
        "TRANSFORMERS_CACHE": str(HF_CACHE_DIR),
        "TORCH_HOME": str(TORCH_CACHE_DIR),
        "TEMP": str(TMP_CACHE_DIR),
        "TMP": str(TMP_CACHE_DIR),
    }
    for k, v in env_map.items():
        os.environ[k] = v
    return env_map


PRIMARY_MODEL_ID = os.environ.get("SCENEMINDX_EXPLAIN_MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507")
OLLAMA_BASE_URL = os.environ.get("SCENEMINDX_OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL_NAME = os.environ.get("SCENEMINDX_OLLAMA_MODEL", "qwen3.5:4b")
EXTERNAL_API_URL = os.environ.get("SCENEMINDX_EXPLAIN_API_URL", "").strip()
EXTERNAL_API_KEY = os.environ.get("SCENEMINDX_EXPLAIN_API_KEY", "").strip()
EXTERNAL_API_MODEL = os.environ.get("SCENEMINDX_EXPLAIN_API_MODEL", "gpt-4o-mini").strip()

MAX_CONTEXT_CHARS = int(os.environ.get("SCENEMINDX_EXPLAIN_MAX_CTX", "6000"))
MAX_NEW_TOKENS = int(os.environ.get("SCENEMINDX_EXPLAIN_MAX_TOKENS", "384"))
GENERATION_TEMPERATURE = float(os.environ.get("SCENEMINDX_EXPLAIN_TEMP", "0.25"))
REQUEST_TIMEOUT_SECONDS = int(os.environ.get("SCENEMINDX_EXPLAIN_TIMEOUT", "120"))
VRAM_SAFE_BUDGET_MIB = 7800.0
