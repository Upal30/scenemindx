"""
Part 15 — Standalone FastAPI Explanation API.
Endpoints:
  POST /api/v1/explanation/generate
  POST /api/v1/explanation/follow-up
  GET  /api/v1/explanation/health
  GET  /api/v1/explanation/models
  POST /api/v1/explanation/feedback
"""

from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ENGINE_ROOT = Path(__file__).resolve().parents[1]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from core.explanation_engine import SceneMindXExplanationEngine

app = FastAPI(
    title="SceneMindX Independent Explanation Engine API",
    version="1.0.0",
    description="Pretrained bilingual (EN/BN) explanation service decoupled from SceneMindX F01–F12.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Tenant-ID"],
)

_engine = SceneMindXExplanationEngine(prefer_provider="auto", auto_unload_gpu=True)
_feedback_log: List[Dict[str, Any]] = []


class GenerateExplanationRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    user_query: str = Field(..., min_length=1)
    session_id: str = Field(default="default_session")
    explicit_language: Optional[str] = None
    use_llm: bool = True
    analysis_payload: Dict[str, Any] = Field(default_factory=dict)


class FollowUpRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    user_query: str = Field(..., min_length=1)
    explicit_language: Optional[str] = None
    use_llm: bool = True
    analysis_payload: Dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    video_id: str
    session_id: str
    rating: int = Field(..., ge=1, le=5)
    comment: Optional[str] = None


@app.post("/api/v1/explanation/generate")
def generate_explanation(req: GenerateExplanationRequest) -> Dict[str, Any]:
    res = _engine.explain(
        raw_analysis_payload=req.analysis_payload,
        user_query=req.user_query,
        session_id=req.session_id,
        video_id=req.video_id,
        explicit_language=req.explicit_language,
        use_llm=req.use_llm,
    )
    return {"status_code": 200, "data": res}


@app.post("/api/v1/explanation/follow-up")
def follow_up_explanation(req: FollowUpRequest) -> Dict[str, Any]:
    res = _engine.explain(
        raw_analysis_payload=req.analysis_payload,
        user_query=req.user_query,
        session_id=req.session_id,
        video_id=req.video_id,
        explicit_language=req.explicit_language,
        use_llm=req.use_llm,
    )
    return {"status_code": 200, "data": res}


@app.get("/api/v1/explanation/health")
def explanation_health() -> Dict[str, Any]:
    inv = _engine.registry.inventory()
    return {
        "status_code": 200,
        "status": "HEALTHY",
        "independent_service": True,
        "active_preferred_provider": inv["active_preferred_provider"],
        "model_loaded_in_vram": _engine.loader.is_loaded,
        "gpu_telemetry": _engine.loader.last_telemetry(),
    }


@app.get("/api/v1/explanation/models")
def explanation_models() -> Dict[str, Any]:
    return {"status_code": 200, "inventory": _engine.registry.inventory()}


@app.post("/api/v1/explanation/feedback")
def explanation_feedback(req: FeedbackRequest) -> Dict[str, Any]:
    rec = {
        "feedback_id": f"fb_{uuid.uuid4().hex[:8]}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **req.model_dump(),
    }
    _feedback_log.append(rec)
    log_file = ENGINE_ROOT / "logs" / "feedback.jsonl"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"status_code": 200, "recorded": rec}
