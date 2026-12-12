"""
Centralized environment-driven configuration for SceneMindX Release.
Resolves all model, data, upload, and database paths relative to SCENEMINDX_ROOT
with zero hardcoded machine-specific paths.
"""

from __future__ import annotations

import os
from pathlib import Path


def _load_dotenv_if_present(root: Path) -> None:
    env_file = root / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


REPO_ROOT = Path(
    os.environ.get("SCENEMINDX_ROOT", str(Path(__file__).resolve().parents[2]))
).resolve()
_load_dotenv_if_present(REPO_ROOT)

SCENEMINDX_ROOT = Path(os.environ.get("SCENEMINDX_ROOT", str(REPO_ROOT))).resolve()
SCENEMINDX_MODELS_DIR = Path(
    os.environ.get("SCENEMINDX_MODELS_DIR", str(SCENEMINDX_ROOT / "models"))
).resolve()
SCENEMINDX_DATA_DIR = Path(
    os.environ.get("SCENEMINDX_DATA_DIR", str(SCENEMINDX_ROOT / "data"))
).resolve()
SCENEMINDX_UPLOAD_DIR = Path(
    os.environ.get("SCENEMINDX_UPLOAD_DIR", str(SCENEMINDX_DATA_DIR / "uploads"))
).resolve()
SCENEMINDX_REPORTS_DIR = Path(
    os.environ.get("SCENEMINDX_REPORTS_DIR", str(SCENEMINDX_DATA_DIR / "reports"))
).resolve()
SCENEMINDX_DATABASE_PATH = Path(
    os.environ.get(
        "SCENEMINDX_DATABASE_PATH",
        str(SCENEMINDX_DATA_DIR / "cache" / "scenemindx_visual_evidence.sqlite3"),
    )
).resolve()
RAG_DATABASE_PATH = Path(
    os.environ.get(
        "RAG_DATABASE_PATH",
        str(SCENEMINDX_DATA_DIR / "rag" / "scenemindx_evidence_rag.sqlite3"),
    )
).resolve()

API_HOST = os.environ.get("API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("API_PORT", "8000"))
FRONTEND_API_URL = os.environ.get("FRONTEND_API_URL", f"http://{API_HOST}:{API_PORT}")
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
OFFLINE_MODE = os.environ.get("SCENEMINDX_OFFLINE", "1").strip().lower() in {"1", "true", "yes"}
