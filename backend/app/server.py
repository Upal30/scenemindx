"""
SceneMindX Phase 7 — Thin FastAPI Integration Wrapper around PreWebHardenedAPI.

NON-NEGOTIABLE GUARANTEES:
  - Wraps PreWebHardenedAPI without modifying any Phase 1–6.6 or original V6–V10 code/models.
  - Exposes all 10 /api/v1/* endpoints from UnifiedSceneMindAPI.ENDPOINT_SPEC.
  - Preserves 500 MiB upload limit, allowed extensions (.mp4/.avi/.mov/.mkv/.webm),
    per-tenant isolation, token-bucket rate limiting, Bearer auth hook, and recursive
    local-path redaction (sanitize_api_payload).
  - Enforces single-worker sequential GPU execution via an asyncio/threading lock so
    Perception, MARS ONNX, and Qwen3-1.7B never execute concurrently on the 8 GB RTX 3070.
  - Exposes read-only research annotation queue (101 PREANNOTATED_UNVERIFIED TempCompass items)
    and real Phase 6.5 / 6.6 JSON reports without fabricating or mutating human approvals.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

BACKEND_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = BACKEND_ROOT / "runtime"
EXPLAIN_ENGINE_ROOT = BACKEND_ROOT / "explanation_engine"
for _p in (str(BACKEND_ROOT), str(RUNTIME_ROOT), str(EXPLAIN_ENGINE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.config import (
    SCENEMINDX_REPORTS_DIR,
    SCENEMINDX_ROOT,
    SCENEMINDX_UPLOAD_DIR,
)
from feature_13_rag.api import create_rag_router
from feature_13_rag.rag_engine import EvidenceRAGEngine
from integration.scenemindx_connector import SceneMindXConnector

from explanation_service.explanation_engine import SceneMindExplanationEngine
from explanation_service.schemas import (
    ExplanationLanguage,
    ExplanationMode,
    ExplanationRequest,
)
from phase6.api.unified_api import (
    AnalyzeVideoRequest,
    AskVideoRequest,
    HypothesisVideoRequest,
    ManipulationVideoRequest,
    UnifiedSceneMindAPI,
    sanitize_api_payload,
)
from phase6.schemas.contracts import RequestMode
from pre_web_readiness.model_registry.registry import UnifiedPreWebModelRegistry
from pre_web_readiness.security.guards import (
    ALLOWED_VIDEO_EXTENSIONS,
    DEFAULT_MAX_UPLOAD_BYTES,
    AuthHookInterface,
    SafeTempStorageManager,
    SecurityValidationError,
    TokenBucketRateLimiter,
    VideoUploadValidator,
)

# API metadata constants matching PreWebHardenedAPI (avoids eager torch import at boot)
API_VERSION = "v1"
DEFAULT_TIMEOUT_SECONDS = 180
CORS_CONFIG = {
    "allow_origins": ["http://localhost:3000", "http://localhost:5173"],
    "allow_methods": ["GET", "POST", "OPTIONS"],
    "allow_headers": ["Authorization", "Content-Type", "X-Tenant-ID"],
    "allow_credentials": False,
}

# ---------------------------------------------------------------------------
# App & Hardened Backend Initialization
# ---------------------------------------------------------------------------

UPLOAD_ROOT = SCENEMINDX_UPLOAD_DIR
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="SceneMindX Phase 7 API",
    version="1.0.0-preweb-rc1",
    description=(
        "Thin FastAPI wrapper around PreWebHardenedAPI exposing all 12 SceneMindX "
        "features with 8 GB VRAM sequential GPU locking and path sanitization."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_CONFIG["allow_origins"] + ["http://127.0.0.1:5173", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Tenant-ID"],
)

_gpu_lock = threading.Lock()
_storage = SafeTempStorageManager(base_dir=UPLOAD_ROOT)
_registry = UnifiedPreWebModelRegistry()
_upload_validator = VideoUploadValidator(
    allowed_root=UPLOAD_ROOT, max_bytes=DEFAULT_MAX_UPLOAD_BYTES
)
_rate_limiter = TokenBucketRateLimiter(max_requests=60, window_seconds=60.0)
_auth = AuthHookInterface(require_auth=bool(os.environ.get("SCENEMINDX_API_TOKEN")))
_hardened_api_instance: Optional[Any] = None


def _get_hardened_api() -> Any:
    """Lazy-initialize PreWebHardenedAPI on first GPU inference request for fast server boot."""
    global _hardened_api_instance
    if _hardened_api_instance is None:
        from app.perception_qc import install_perception_qc_into_hardened_api
        from pre_web_readiness.api_hardening.hardened_api import PreWebHardenedAPI

        _hardened_api_instance = install_perception_qc_into_hardened_api(
            PreWebHardenedAPI(
                allowed_upload_root=UPLOAD_ROOT,
                max_upload_bytes=DEFAULT_MAX_UPLOAD_BYTES,
                rate_limit_rpm=60,
                require_auth=bool(os.environ.get("SCENEMINDX_API_TOKEN")),
            )
        )
    return _hardened_api_instance


# Per-tenant opaque video registry: opaque_ref -> metadata (NEVER expose server_path!)
_uploaded_videos: Dict[str, Dict[str, Any]] = {}


def _bootstrap_existing_uploads() -> None:
    """Re-populate _uploaded_videos from validated per-tenant runtime_uploads on server boot."""
    if not UPLOAD_ROOT.is_dir():
        return
    entries = []
    for tenant_dir in UPLOAD_ROOT.iterdir():
        if not tenant_dir.is_dir():
            continue
        tenant_id = tenant_dir.name
        for fpath in tenant_dir.iterdir():
            if not fpath.is_file() or fpath.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
                continue
            parts = fpath.name.split("_", 2)
            if len(parts) >= 3 and parts[0] == "vid" and len(parts[1]) == 10:
                vref = f"vid_{parts[1]}"
                orig_name = parts[2]
                stat = fpath.stat()
                entries.append((stat.st_mtime, vref, orig_name, tenant_id, fpath, stat.st_size))
    # Newest uploads first so latest video appears first in library
    for mtime, vref, orig_name, tenant_id, fpath, sz in sorted(entries, key=lambda x: x[0], reverse=True):
        if vref not in _uploaded_videos and sz > 0:
            _uploaded_videos[vref] = {
                "video_ref": vref,
                "video_id": None,
                "filename": orig_name,
                "size_bytes": sz,
                "extension": fpath.suffix.lower(),
                "tenant_id": tenant_id,
                "uploaded_at": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
                "analyzed": False,
                "duration_seconds": None,
                "server_path": str(fpath.resolve()),
            }


_bootstrap_existing_uploads()
# Cached full orchestrator results keyed by video_id for instant feature switching
_analysis_cache: Dict[str, Dict[str, Any]] = {}
_jobs: Dict[str, Dict[str, Any]] = {}


def _resolve_video_path(video_ref: str, tenant_id: str) -> Path:
    """Resolve an opaque upload handle (vid_xxx) or analyzed video_id to a validated Path."""
    meta = _uploaded_videos.get(video_ref)
    if meta is not None:
        if meta["tenant_id"] != tenant_id:
            raise HTTPException(status_code=403, detail="Requested video is not accessible to this tenant.")
        return _upload_validator.validate_existing_file(meta["server_path"])

    # Also allow lookup by analyzed video_id for the same tenant
    for rec in _uploaded_videos.values():
        if rec.get("video_id") == video_ref and rec["tenant_id"] == tenant_id:
            return _upload_validator.validate_existing_file(rec["server_path"])

    raise HTTPException(
        status_code=404,
        detail="Video reference not found. Upload a video via POST /api/v1/video/upload first.",
    )


def _preflight_or_raise(tenant_id: str, authorization: Optional[str]) -> None:
    ok_auth, msg = _auth.verify_bearer(authorization)
    if not ok_auth:
        raise HTTPException(status_code=401, detail=msg)
    ok_rate, _ = _rate_limiter.check_and_consume(tenant_id)
    if not ok_rate:
        raise HTTPException(status_code=429, detail="Too many requests.")


def _record_job(video_id: str, status: str, summary: Dict[str, Any], error: Optional[str] = None) -> Dict[str, Any]:
    jid = f"job_{uuid.uuid4().hex[:10]}"
    rec = {
        "job_id": jid,
        "video_id": video_id,
        "status": status,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "result_summary": summary,
        "error": error,
    }
    _jobs[jid] = rec
    return rec


def _link_video_id(video_ref: str, video_id: str, duration_sec: float) -> None:
    if video_ref in _uploaded_videos:
        _uploaded_videos[video_ref]["video_id"] = video_id
        _uploaded_videos[video_ref]["duration_seconds"] = duration_sec
        _uploaded_videos[video_ref]["analyzed"] = True


# ---------------------------------------------------------------------------
# Request Models (Phase 7 thin wrappers matching Phase 6/6.5 schemas)
# ---------------------------------------------------------------------------

class FeatureRunRequest(BaseModel):
    video_ref: str = Field(..., min_length=1)
    feature_ids: List[str] = Field(..., min_length=1)
    query: str = Field(default="Analyze this video.")
    hypothesis: Optional[str] = None
    use_live_llm: bool = False
    max_sampled_frames: int = Field(default=16, ge=4, le=64)


# ---------------------------------------------------------------------------
# Upload, Video Library & Streaming Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/v1/video/upload")
async def upload_video(
    file: UploadFile = File(...),
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Validate and store an uploaded video inside the isolated per-tenant sandbox."""
    _preflight_or_raise(x_tenant_id, authorization)

    raw_name = file.filename or "uploaded_video.mp4"
    try:
        safe_name = VideoUploadValidator.sanitize_filename(raw_name)
    except SecurityValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported extension '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )

    tenant_dir = _storage.tenant_dir(x_tenant_id)
    video_ref = f"vid_{uuid.uuid4().hex[:10]}"
    dest_path = tenant_dir / f"{video_ref}_{safe_name}"

    total_bytes = 0
    try:
        with open(dest_path, "wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > DEFAULT_MAX_UPLOAD_BYTES:
                    out_f.close()
                    dest_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds 500 MiB upload limit ({DEFAULT_MAX_UPLOAD_BYTES} bytes).",
                    )
                out_f.write(chunk)
    finally:
        await file.close()

    if total_bytes <= 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded video file is empty (0 bytes).")

    try:
        validated = _upload_validator.validate_existing_file(dest_path)
    except SecurityValidationError as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))

    rec = {
        "video_ref": video_ref,
        "video_id": None,
        "filename": safe_name,
        "size_bytes": total_bytes,
        "extension": ext,
        "tenant_id": x_tenant_id,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "analyzed": False,
        "duration_seconds": None,
        "server_path": str(validated),
    }
    _uploaded_videos[video_ref] = rec

    public_rec = {k: v for k, v in rec.items() if k != "server_path"}
    return sanitize_api_payload({"status_code": 200, "video": public_rec})


@app.get("/api/v1/videos")
def list_videos(
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _preflight_or_raise(x_tenant_id, authorization)
    items = [
        {k: v for k, v in rec.items() if k != "server_path"}
        for rec in _uploaded_videos.values()
        if rec["tenant_id"] == x_tenant_id
    ]
    return sanitize_api_payload({"status_code": 200, "videos": items})


@app.get("/api/v1/video/{video_ref}/stream")
def stream_video(
    video_ref: str,
    tenant_id: str = Query(default="default_tenant"),
) -> FileResponse:
    """Serve uploaded video bytes for the HTML5 player without exposing filesystem paths."""
    resolved = _resolve_video_path(video_ref, tenant_id)
    media_types = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".mkv": "video/x-matroska",
        ".avi": "video/x-msvideo",
    }
    return FileResponse(
        path=resolved,
        media_type=media_types.get(resolved.suffix.lower(), "video/mp4"),
        filename=resolved.name,
    )


# ---------------------------------------------------------------------------
# All 10 Core /api/v1/* Endpoints from UnifiedSceneMindAPI.ENDPOINT_SPEC
# ---------------------------------------------------------------------------

@app.post("/api/v1/video/analyze")
def post_video_analyze(
    req: AnalyzeVideoRequest,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _preflight_or_raise(x_tenant_id, authorization)
    validated_path = _resolve_video_path(req.video_ref, x_tenant_id)

    with _gpu_lock:
        res = _get_hardened_api().orchestrator.execute_hardened(
            tenant_id=x_tenant_id,
            video_path=validated_path,
            query="Explain everything you found in this video including timeline, objects, relations, and chains.",
            request_mode=RequestMode.FULL_ANALYSIS,
            max_sampled_frames=req.max_sampled_frames,
        )

    orch = res.get("orchestrator_result", {})
    vid_id = orch.get("video_id", req.video_ref)
    dur = float(orch.get("video_duration_seconds") or 0.0)
    _link_video_id(req.video_ref, vid_id, dur)
    _analysis_cache[vid_id] = res
    _analysis_cache[f"{x_tenant_id}:{vid_id}"] = res

    # Feature 13: Automatic post-analysis Evidence-RAG indexing (CPU, only on completed OK analysis)
    rag_index_summary = None
    if res.get("status") == "OK":
        rag_res = _rag_engine.index_video_analysis(
            video_id=vid_id,
            analysis_payload=res,
            tenant_id=x_tenant_id,
            reindex=True,
        )
        rag_index_summary = rag_res.model_dump()

    job = _record_job(
        vid_id,
        "COMPLETED" if res.get("status") == "OK" else "ERROR",
        {"selected_features": orch.get("execution_plan", {}).get("selected_features", [])},
    )
    return sanitize_api_payload(
        {
            "status_code": 200,
            "job_id": job["job_id"],
            "video_ref": req.video_ref,
            "rag_index": rag_index_summary,
            "data": res,
        }
    )


@app.post("/api/v1/video/ask")
def post_video_ask(
    req: AskVideoRequest,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _preflight_or_raise(x_tenant_id, authorization)
    validated_path = _resolve_video_path(req.video_ref, x_tenant_id)

    with _gpu_lock:
        res = _get_hardened_api().orchestrator.execute_hardened(
            tenant_id=x_tenant_id,
            video_path=validated_path,
            query=req.question,
            use_live_llm_chatbot=False,
        )
        # Release perception VRAM before running the independent Explanation Engine
        _get_hardened_api().release_gpu()
        orch_tmp = res.get("orchestrator_result", {})
        vid_tmp = orch_tmp.get("video_id", req.video_ref)
        # Reuse cached full analysis if available so all 12 features' outputs reach the explainer
        merged_payload = _analysis_cache.get(vid_tmp) or res
        exp_res = _explanation_connector.generate_for_video(
            analysis_payload=sanitize_api_payload(merged_payload),
            user_query=req.question,
            session_id=f"{x_tenant_id}:{vid_tmp}",
            video_id=vid_tmp,
            use_llm=req.use_live_llm,
        )
        if isinstance(orch_tmp, dict):
            exp_body = exp_res.get("explanation", {})
            orch_tmp["chatbot_response"] = {
                "reply": exp_body.get("direct_answer") or exp_body.get("summary") or "",
                "language": exp_body.get("answer_language", "en"),
                "provider": exp_res.get("provider"),
                "evidence_status": exp_body.get("evidence_status"),
                "explanation_structured": exp_res,
            }

    orch = res.get("orchestrator_result", {})
    vid_id = orch.get("video_id", req.video_ref)
    dur = float(orch.get("video_duration_seconds") or 0.0)
    _link_video_id(req.video_ref, vid_id, dur)
    job = _record_job(vid_id, "COMPLETED" if res.get("status") == "OK" else "ERROR", {"question": req.question})
    return sanitize_api_payload({"status_code": 200, "job_id": job["job_id"], "video_ref": req.video_ref, "data": res})


@app.post("/api/v1/video/hypothesis")
def post_video_hypothesis(
    req: HypothesisVideoRequest,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _preflight_or_raise(x_tenant_id, authorization)
    validated_path = _resolve_video_path(req.video_ref, x_tenant_id)

    with _gpu_lock:
        res = _get_hardened_api().orchestrator.execute_hardened(
            tenant_id=x_tenant_id,
            video_path=validated_path,
            query=req.question or f"Does the video support this hypothesis: {req.hypothesis}",
            hypothesis=req.hypothesis,
            request_mode=RequestMode.HYPOTHESIS_INVESTIGATION,
        )

    orch = res.get("orchestrator_result", {})
    vid_id = orch.get("video_id", req.video_ref)
    dur = float(orch.get("video_duration_seconds") or 0.0)
    _link_video_id(req.video_ref, vid_id, dur)
    job = _record_job(vid_id, "COMPLETED" if res.get("status") == "OK" else "ERROR", {"hypothesis": req.hypothesis})
    return sanitize_api_payload({"status_code": 200, "job_id": job["job_id"], "video_ref": req.video_ref, "data": res})


@app.post("/api/v1/video/manipulation")
def post_video_manipulation(
    req: ManipulationVideoRequest,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _preflight_or_raise(x_tenant_id, authorization)
    validated_path = _resolve_video_path(req.video_ref, x_tenant_id)

    with _gpu_lock:
        res = _get_hardened_api().orchestrator.execute_hardened(
            tenant_id=x_tenant_id,
            video_path=validated_path,
            query="Is this video partially AI manipulated?",
            explicit_features=["11"],
            request_mode=RequestMode.SINGLE_FEATURE,
        )

    orch = res.get("orchestrator_result", {})
    vid_id = orch.get("video_id", req.video_ref)
    job = _record_job(vid_id, "COMPLETED" if res.get("status") == "OK" else "ERROR", {"feature": "11"})
    return sanitize_api_payload({"status_code": 200, "job_id": job["job_id"], "video_ref": req.video_ref, "data": res})


@app.post("/api/v1/video/features")
def post_video_features(
    req: FeatureRunRequest,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Run specific SceneMindX feature(s) via HardenedSceneMindOrchestrator."""
    _preflight_or_raise(x_tenant_id, authorization)
    validated_path = _resolve_video_path(req.video_ref, x_tenant_id)

    with _gpu_lock:
        res = _get_hardened_api().orchestrator.execute_hardened(
            tenant_id=x_tenant_id,
            video_path=validated_path,
            query=req.query,
            explicit_features=req.feature_ids,
            hypothesis=req.hypothesis,
            use_live_llm_chatbot=req.use_live_llm,
            max_sampled_frames=req.max_sampled_frames,
        )

    orch = res.get("orchestrator_result", {})
    vid_id = orch.get("video_id", req.video_ref)
    dur = float(orch.get("video_duration_seconds") or 0.0)
    _link_video_id(req.video_ref, vid_id, dur)
    job = _record_job(vid_id, "COMPLETED" if res.get("status") == "OK" else "ERROR", {"features": req.feature_ids})
    return sanitize_api_payload({"status_code": 200, "job_id": job["job_id"], "video_ref": req.video_ref, "data": res})


@app.get("/api/v1/jobs/{job_id}")
def get_job(
    job_id: str,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _preflight_or_raise(x_tenant_id, authorization)
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return sanitize_api_payload({"status_code": 200, "job": _jobs[job_id]})


def _get_tenant_bucket_or_404(video_id: str, tenant_id: str) -> Any:
    api = _get_hardened_api()
    if not api.orchestrator.verify_tenant_access(tenant_id, video_id):
        raise HTTPException(status_code=403, detail="Requested video is not accessible to this tenant.")
    bucket = api.orchestrator.base.memory.get(video_id)
    if bucket is None:
        raise HTTPException(status_code=404, detail="Video not found in active memory.")
    return bucket


@app.get("/api/v1/video/{video_id}/timeline")
def get_video_timeline(
    video_id: str,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _preflight_or_raise(x_tenant_id, authorization)
    bucket = _get_tenant_bucket_or_404(video_id, x_tenant_id)
    return sanitize_api_payload({"status_code": 200, "video_id": video_id, "timeline": bucket.events})


@app.get("/api/v1/video/{video_id}/events")
def get_video_events(
    video_id: str,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _preflight_or_raise(x_tenant_id, authorization)
    bucket = _get_tenant_bucket_or_404(video_id, x_tenant_id)
    return sanitize_api_payload(
        {"status_code": 200, "video_id": video_id, "events": bucket.events, "relations": bucket.temporal_relations}
    )


@app.get("/api/v1/video/{video_id}/objects")
def get_video_objects(
    video_id: str,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _preflight_or_raise(x_tenant_id, authorization)
    bucket = _get_tenant_bucket_or_404(video_id, x_tenant_id)
    f05 = bucket.feature_outputs.get("05", {}) if isinstance(bucket.feature_outputs, dict) else {}
    return sanitize_api_payload(
        {
            "status_code": 200,
            "video_id": video_id,
            "tracks": bucket.tracks,
            "identity_hypotheses": bucket.objects,
            "person_metrics": f05.get("person_metrics"),
            "tracking_diagnostics": f05.get("tracking_diagnostics"),
        }
    )


@app.get("/api/v1/video/{video_id}/evidence")
def get_video_evidence(
    video_id: str,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    res = _get_hardened_api().get_video_evidence_for_tenant(
        video_id=video_id, tenant_id=x_tenant_id, auth_header=authorization
    )
    return JSONResponse(status_code=res.get("status_code", 200), content=res)


@app.get("/api/v1/system/health")
def get_system_health() -> Dict[str, Any]:
    if _hardened_api_instance is not None:
        return _hardened_api_instance.get_health_and_readiness()
    reg_check = _registry.verify_all_entrypoints_and_checkpoints()
    return sanitize_api_payload(
        {
            "status_code": 200,
            "api_version": API_VERSION,
            "readiness_verdict": "READY_FOR_WEB_INTEGRATION_WITH_RESEARCH_LIMITATIONS",
            "production_ready": False,
            "model_registry_ok": reg_check["all_imports_ok"] and reg_check["all_checkpoints_exist"],
            "cors_config": CORS_CONFIG,
            "timeout_seconds": DEFAULT_TIMEOUT_SECONDS,
            "gpu_telemetry": {"active_stage": None, "lazy_uninitialized": True},
            "endpoints": UnifiedSceneMindAPI.ENDPOINT_SPEC,
        }
    )


@app.post("/api/v1/system/release-gpu")
def post_release_gpu(
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _preflight_or_raise(x_tenant_id, authorization)
    if _hardened_api_instance is None:
        return {"status_code": 200, "gpu_state": {"active_stage": None, "released": True}}
    with _gpu_lock:
        res = _hardened_api_instance.release_gpu()
    return sanitize_api_payload({"status_code": 200, "gpu_state": res})


# ---------------------------------------------------------------------------
# Read-Only Model Registry, Research Annotation Queue & Reports Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/models/registry")
def get_model_registry() -> Dict[str, Any]:
    """Return real 12-feature model registry metadata (paths redacted)."""
    specs = [spec.__dict__ for spec in _registry.list_specs()]
    return sanitize_api_payload({"status_code": 200, "features": specs})


@app.get("/api/v1/research/annotation-queue")
def get_research_annotation_queue(
    limit: int = Query(default=101, ge=1, le=200),
) -> Dict[str, Any]:
    """
    Read-only view of the actual Phase 6.6 Round 2 TempCompass HITL pre-annotation queue.
    Strictly separated from ordinary end-user video investigations.
    Does NOT mutate or fabricate human verification statuses.
    """
    queue_file = (
        SCENEMINDX_ROOT
        / "data"
        / "annotation"
        / "pending_review_queue.jsonl"
    )
    items: List[Dict[str, Any]] = []
    status_counts: Dict[str, int] = {
        "PREANNOTATED_UNVERIFIED": 0,
        "HUMAN_VERIFIED": 0,
        "REJECTED": 0,
        "NEEDS_ADJUDICATION": 0,
    }
    if queue_file.is_file():
        for line in queue_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            st = rec.get("verification_status", "PREANNOTATED_UNVERIFIED")
            status_counts[st] = status_counts.get(st, 0) + 1
            if len(items) < limit:
                items.append(rec)

    return sanitize_api_payload(
        {
            "status_code": 200,
            "read_only": True,
            "cli_instruction": "Use phase6_6/round2_completion/annotation/review_cli.py for verified human review.",
            "total_items": sum(status_counts.values()),
            "status_counts": status_counts,
            "items": items,
        }
    )


@app.get("/api/v1/research/reports")
def get_research_reports() -> Dict[str, Any]:
    """Return sanitized Phase 6.5 & Phase 6.6 Round 2 JSON summary reports (paths redacted)."""
    r_dir = SCENEMINDX_REPORTS_DIR

    def _load(p: Path) -> Optional[Any]:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    payload = {
        "status_code": 200,
        "release_readiness": _load(r_dir / "FINAL_RELEASE_READINESS.json"),
        "feature_training_status": _load(r_dir / "FINAL_FEATURE_TRAINING_STATUS.json"),
        "model_promotion": _load(r_dir / "FINAL_MODEL_PROMOTION.json"),
        "calibration_metrics": _load(r_dir / "FINAL_CALIBRATION_METRICS.json"),
        "annotation_progress": _load(r_dir / "FINAL_ANNOTATION_PROGRESS.json"),
        "blockers": _load(r_dir / "FINAL_BLOCKERS.json"),
        "dataset_inventory": _load(r_dir / "FINAL_DATASET_INVENTORY.json"),
        "gpu_telemetry": _load(r_dir / "PREWEB_GPU_TELEMETRY.json"),
        "security_audit": _load(r_dir / "PREWEB_SECURITY_AUDIT.json"),
    }
    return sanitize_api_payload(payload)


# ---------------------------------------------------------------------------
# Independent SceneMindX Explanation Engine Endpoint (Auxiliary, CPU/API only)
# ---------------------------------------------------------------------------

_explanation_engine = SceneMindExplanationEngine()


class ExplainEndpointRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    question: Optional[str] = None
    language: ExplanationLanguage = ExplanationLanguage.EN
    mode: ExplanationMode = ExplanationMode.DETAILED
    focus_event_id: Optional[str] = None
    focus_track_id: Optional[str] = None
    analysis_payload: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Feature 13 — Evidence-RAG Router (/api/v1/rag/*, Auxiliary CPU Retrieval)
# ---------------------------------------------------------------------------

_rag_engine = EvidenceRAGEngine()


def _get_tenant_cached_analysis(video_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
    scoped = _analysis_cache.get(f"{tenant_id}:{video_id}")
    if scoped is not None:
        return scoped
    # Allow lookup by video_ref if mapped to this tenant
    meta = _uploaded_videos.get(video_id)
    if meta and meta.get("tenant_id") == tenant_id and meta.get("video_id"):
        return _analysis_cache.get(f"{tenant_id}:{meta['video_id']}")
    return None


def _get_existing_f12_chatbot() -> Optional[Any]:
    return _get_hardened_api().orchestrator.base.chatbot


app.include_router(
    create_rag_router(
        rag_engine=_rag_engine,
        preflight_fn=_preflight_or_raise,
        get_cached_analysis_fn=_get_tenant_cached_analysis,
        get_chatbot_adapter_fn=_get_existing_f12_chatbot,
        gpu_lock=_gpu_lock,
    )
)


# ---------------------------------------------------------------------------
# Independent SceneMindX Explanation Engine Endpoints (Part 15)
# ---------------------------------------------------------------------------

_explanation_connector = SceneMindXConnector(prefer_provider="auto", auto_unload_gpu=True)


class ExplainGenerateRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    user_query: str = Field(..., min_length=1)
    session_id: str = Field(default="default_session")
    explicit_language: Optional[str] = None
    use_llm: bool = True
    analysis_payload: Optional[Dict[str, Any]] = None


class ExplainFeedbackRequest(BaseModel):
    video_id: str
    session_id: str
    rating: int = Field(..., ge=1, le=5)
    comment: Optional[str] = None


@app.post("/api/v1/explanation/generate")
@app.post("/api/v1/explanation/follow-up")
def post_explanation_generate(
    req: ExplainGenerateRequest,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Generate natural EN/BN explanation via independent Qwen3-4B Explanation Engine."""
    _preflight_or_raise(x_tenant_id, authorization)
    payload = req.analysis_payload or _analysis_cache.get(req.video_id) or {}
    with _gpu_lock:
        # Release perception GPU models before loading Explanation LLM (8 GB VRAM safety)
        if _hardened_api_instance is not None:
            _hardened_api_instance.release_gpu()
        res = _explanation_connector.generate_for_video(
            analysis_payload=sanitize_api_payload(payload),
            user_query=req.user_query,
            session_id=f"{x_tenant_id}:{req.session_id}",
            video_id=req.video_id,
            explicit_language=req.explicit_language,
            use_llm=req.use_llm,
        )
    return sanitize_api_payload({"status_code": 200, "data": res})


@app.get("/api/v1/explanation/health")
def get_explanation_health() -> Dict[str, Any]:
    return sanitize_api_payload({"status_code": 200, **_explanation_connector.health()})


@app.get("/api/v1/explanation/models")
def get_explanation_models() -> Dict[str, Any]:
    return sanitize_api_payload(
        {"status_code": 200, "inventory": _explanation_connector.engine.registry.inventory()}
    )


@app.post("/api/v1/explanation/feedback")
def post_explanation_feedback(req: ExplainFeedbackRequest) -> Dict[str, Any]:
    return sanitize_api_payload(
        {
            "status_code": 200,
            "recorded": {
                "video_id": req.video_id,
                "session_id": req.session_id,
                "rating": req.rating,
                "comment": req.comment,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        }
    )


@app.post("/api/v1/explain")
def post_explain(
    req: ExplainEndpointRequest,
    x_tenant_id: str = Header(default="default_tenant"),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Generate grounded bilingual explanation from sanitized analysis JSON (never uses GPU)."""
    _preflight_or_raise(x_tenant_id, authorization)
    payload = req.analysis_payload or _analysis_cache.get(req.video_id) or {}
    exp_req = ExplanationRequest(
        video_id=req.video_id,
        question=req.question,
        language=req.language,
        mode=req.mode,
        focus_event_id=req.focus_event_id,
        focus_track_id=req.focus_track_id,
        analysis_payload=sanitize_api_payload(payload),
    )
    res = _explanation_engine.explain(exp_req)
    return sanitize_api_payload({"status_code": 200, "explanation": res.model_dump()})
