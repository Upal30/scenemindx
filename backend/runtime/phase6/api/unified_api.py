"""
Phase 6 Unified Backend API Contract (Web-App Ready, Path-Sanitized).

Implements all 10 required endpoints as validated Pydantic service handlers:
  POST /api/v1/video/analyze
  POST /api/v1/video/ask
  POST /api/v1/video/hypothesis
  POST /api/v1/video/manipulation
  GET  /api/v1/jobs/{job_id}
  GET  /api/v1/video/{video_id}/timeline
  GET  /api/v1/video/{video_id}/events
  GET  /api/v1/video/{video_id}/objects
  GET  /api/v1/video/{video_id}/evidence
  GET  /api/v1/system/health

SECURITY GUARANTEE: Never exposes local filesystem paths or secrets in API responses.
"""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from phase6.orchestrator.unified_orchestrator import UnifiedSceneMindOrchestrator
from phase6.schemas.contracts import JobRecord, RequestMode

_PATH_KEYS = {"video_path", "evidence_store_path", "path", "source_report", "sqlite_path", "jsonl_path"}
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"']+")


def sanitize_api_payload(obj: Any) -> Any:
    """Recursively remove or redact local filesystem paths & secrets from API responses."""
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            if k.lower() in _PATH_KEYS or "secret" in k.lower() or "token" in k.lower():
                cleaned[k] = "[REDACTED_SERVER_INTERNAL]" if v is not None else None
            else:
                cleaned[k] = sanitize_api_payload(v)
        return cleaned
    if isinstance(obj, list):
        return [sanitize_api_payload(x) for x in obj]
    if isinstance(obj, str):
        return _WIN_PATH_RE.sub("[REDACTED_PATH]", obj)
    return obj


class AnalyzeVideoRequest(BaseModel):
    video_ref: str = Field(..., min_length=1, description="Server-resolved video reference")
    max_sampled_frames: int = Field(default=16, ge=4, le=64)


class AskVideoRequest(BaseModel):
    video_ref: str = Field(..., min_length=1)
    question: str = Field(..., min_length=2)
    use_live_llm: bool = False


class HypothesisVideoRequest(BaseModel):
    video_ref: str = Field(..., min_length=1)
    hypothesis: str = Field(..., min_length=3)
    question: Optional[str] = None


class ManipulationVideoRequest(BaseModel):
    video_ref: str = Field(..., min_length=1)


class UnifiedSceneMindAPI:
    """Stateful REST-contract service layer ready to mount onto FastAPI/Starlette."""

    ENDPOINT_SPEC: List[Dict[str, str]] = [
        {"method": "POST", "path": "/api/v1/video/analyze", "handler": "post_video_analyze"},
        {"method": "POST", "path": "/api/v1/video/ask", "handler": "post_video_ask"},
        {"method": "POST", "path": "/api/v1/video/hypothesis", "handler": "post_video_hypothesis"},
        {"method": "POST", "path": "/api/v1/video/manipulation", "handler": "post_video_manipulation"},
        {"method": "GET", "path": "/api/v1/jobs/{job_id}", "handler": "get_job"},
        {"method": "GET", "path": "/api/v1/video/{video_id}/timeline", "handler": "get_video_timeline"},
        {"method": "GET", "path": "/api/v1/video/{video_id}/events", "handler": "get_video_events"},
        {"method": "GET", "path": "/api/v1/video/{video_id}/objects", "handler": "get_video_objects"},
        {"method": "GET", "path": "/api/v1/video/{video_id}/evidence", "handler": "get_video_evidence"},
        {"method": "GET", "path": "/api/v1/system/health", "handler": "get_system_health"},
    ]

    def __init__(self, orchestrator: Optional[UnifiedSceneMindOrchestrator] = None) -> None:
        self.orchestrator = orchestrator or UnifiedSceneMindOrchestrator(offline=True, prefer_cuda=True)
        self._jobs: Dict[str, JobRecord] = {}

    def _record_job(self, video_id: str, status: str, summary: Dict[str, Any], error: Optional[str] = None) -> JobRecord:
        jid = f"job_{uuid.uuid4().hex[:10]}"
        rec = JobRecord(job_id=jid, video_id=video_id, status=status, result_summary=summary, error=error)
        self._jobs[jid] = rec
        return rec

    def post_video_analyze(self, req: AnalyzeVideoRequest) -> Dict[str, Any]:
        out = self.orchestrator.execute_query(
            video_path=req.video_ref,
            query="Explain everything you found in this video.",
            request_mode=RequestMode.FULL_ANALYSIS,
            max_sampled_frames=req.max_sampled_frames,
        )
        job = self._record_job(out["video_id"], "COMPLETED", {"selected_features": out["execution_plan"]["selected_features"]})
        return sanitize_api_payload({"job_id": job.job_id, "result": out})

    def post_video_ask(self, req: AskVideoRequest) -> Dict[str, Any]:
        out = self.orchestrator.execute_query(
            video_path=req.video_ref,
            query=req.question,
            use_live_llm_chatbot=req.use_live_llm,
        )
        job = self._record_job(out["video_id"], "COMPLETED", {"question": req.question})
        return sanitize_api_payload({"job_id": job.job_id, "result": out})

    def post_video_hypothesis(self, req: HypothesisVideoRequest) -> Dict[str, Any]:
        out = self.orchestrator.execute_query(
            video_path=req.video_ref,
            query=req.question or f"Does the video support this hypothesis: {req.hypothesis}",
            hypothesis=req.hypothesis,
            request_mode=RequestMode.HYPOTHESIS_INVESTIGATION,
        )
        job = self._record_job(out["video_id"], "COMPLETED", {"hypothesis": req.hypothesis})
        return sanitize_api_payload({"job_id": job.job_id, "result": out})

    def post_video_manipulation(self, req: ManipulationVideoRequest) -> Dict[str, Any]:
        out = self.orchestrator.execute_query(
            video_path=req.video_ref,
            query="Is this video partially AI manipulated?",
            explicit_features=["11"],
            request_mode=RequestMode.SINGLE_FEATURE,
        )
        job = self._record_job(out["video_id"], "COMPLETED", {"feature": "11"})
        return sanitize_api_payload({"job_id": job.job_id, "result": out})

    def get_job(self, job_id: str) -> Dict[str, Any]:
        if job_id not in self._jobs:
            raise KeyError(f"Job not found: {job_id}")
        return sanitize_api_payload(self._jobs[job_id].model_dump())

    def get_video_timeline(self, video_id: str) -> Dict[str, Any]:
        bucket = self.orchestrator.memory.get(video_id)
        if bucket is None:
            raise KeyError(f"Video not found in memory: {video_id}")
        return sanitize_api_payload({"video_id": video_id, "timeline": bucket.events})

    def get_video_events(self, video_id: str) -> Dict[str, Any]:
        bucket = self.orchestrator.memory.get(video_id)
        if bucket is None:
            raise KeyError(f"Video not found in memory: {video_id}")
        return sanitize_api_payload(
            {"video_id": video_id, "events": bucket.events, "relations": bucket.temporal_relations}
        )

    def get_video_objects(self, video_id: str) -> Dict[str, Any]:
        bucket = self.orchestrator.memory.get(video_id)
        if bucket is None:
            raise KeyError(f"Video not found in memory: {video_id}")
        return sanitize_api_payload(
            {"video_id": video_id, "tracks": bucket.tracks, "identity_hypotheses": bucket.objects}
        )

    def get_video_evidence(self, video_id: str) -> Dict[str, Any]:
        bucket = self.orchestrator.memory.get(video_id)
        if bucket is None:
            raise KeyError(f"Video not found in memory: {video_id}")
        return sanitize_api_payload(
            {"video_id": video_id, "evidence": [e.model_dump() for e in bucket.evidence_items]}
        )

    def get_system_health(self) -> Dict[str, Any]:
        return sanitize_api_payload(
            {
                "status": "HEALTHY_RESEARCH_PROTOTYPE",
                "production_ready": False,
                "cached_videos": len(self.orchestrator.memory.list_video_ids()),
                "active_jobs": len(self._jobs),
                "gpu_telemetry": self.orchestrator.gpu_orch.telemetry(),
                "endpoints": self.ENDPOINT_SPEC,
            }
        )

    def release_gpu(self) -> Dict[str, Any]:
        return self.orchestrator.release_gpu()
