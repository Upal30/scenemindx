"""Feature 13 (Evidence-RAG) portable configuration & paths."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(
    os.environ.get("SCENEMINDX_ROOT", str(Path(__file__).resolve().parents[2]))
).resolve()
MODELS_DIR = Path(
    os.environ.get("SCENEMINDX_MODELS_DIR", str(REPO_ROOT / "models"))
).resolve()
DATA_DIR = Path(
    os.environ.get("SCENEMINDX_DATA_DIR", str(REPO_ROOT / "data"))
).resolve()

MINILM_CACHE_ROOT = (
    MODELS_DIR
    / "shared_pretrained"
    / "hf_cache"
    / "models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots"
)

RAG_SQLITE_PATH = Path(
    os.environ.get("RAG_DATABASE_PATH", str(DATA_DIR / "rag" / "scenemindx_evidence_rag.sqlite3"))
).resolve()
RAG_DATA_DIR = RAG_SQLITE_PATH.parent

DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.15
MAX_CONTEXT_CHARS = 3800
AUXILIARY_CAPABILITY_REGISTRATION = {
    "feature_id": "13",
    "official_name": "Evidence-RAG — Auxiliary Retrieval and Generation Capability",
    "kind": "AUXILIARY_RETRIEVAL_AND_GENERATION_SERVICE",
    "is_trained_vision_model": False,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2 (CPU)",
    "vector_store": "SQLite + FTS5 + NumPy Cosine",
    "generator_integration": "Existing F12 Qwen3-1.7B (sequential 8 GB VRAM)",
}


def resolve_cached_minilm_dir() -> Path:
    """Resolve local cached all-MiniLM-L6-v2 snapshot directory inside SCENEMINDX_MODELS_DIR."""
    if MINILM_CACHE_ROOT.is_dir():
        snaps = sorted(p for p in MINILM_CACHE_ROOT.iterdir() if p.is_dir())
        if snaps:
            return snaps[-1]
    raise FileNotFoundError(
        "Cached sentence-transformers/all-MiniLM-L6-v2 snapshot not found under "
        "SCENEMINDX_MODELS_DIR/shared_pretrained/hf_cache. Run `python scripts/download_models.py`."
    )
