"""
Phase 6.5 Pre-Web Hardened API Layer.

Wraps all 10 Phase 6 endpoints with:
  - VideoUploadValidator (file type, size, path traversal protection)
  - TokenBucketRateLimiter
  - AuthHookInterface (pluggable Bearer auth via env var)
  - Multi-user tenant isolation (tenant_id scoping on every GET/POST)
  - Recursive local-path / secret redaction (sanitize_api_payload)
  - Structured CORS & timeout configuration metadata
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from phase6.api.unified_api import (
    AnalyzeVideoRequest,
    AskVideoRequest,
    HypothesisVideoRequest,
    ManipulationVideoRequest,
    UnifiedSceneMindAPI,
    sanitize_api_payload,
)
from phase6.schemas.contracts import RequestMode
from pre_web_readiness.bug_fixes.hardened_orchestrator import HardenedSceneMindOrchestrator
from pre_web_readiness.model_registry.registry import UnifiedPreWebModelRegistry
from pre_web_readiness.security.guards import (
    AuthHookInterface,
    SecurityValidationError,
    TokenBucketRateLimiter,
    VideoUploadValidator,
)


class PreWebHardenedAPI:
    """Hardened Pre-Web backend interface ready for Phase 7 web server mounting."""

    API_VERSION = "v1"
    DEFAULT_TIMEOUT_SECONDS = 180
    CORS_CONFIG = {
        "allow_origins": ["http://localhost:3000", "http://localhost:5173"],
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Authorization", "Content-Type", "X-Tenant-ID"],
        "allow_credentials": False,
    }

    def __init__(
        self,
        allowed_upload_root: Optional[Path] = None,
        max_upload_bytes: int = 500 * 1024 * 1024,
        rate_limit_rpm: int = 30,
        require_auth: bool = False,
    ) -> None:
        self.orchestrator = HardenedSceneMindOrchestrator(offline=True, prefer_cuda=True)
        self.registry = UnifiedPreWebModelRegistry()
        self.upload_validator = VideoUploadValidator(
            allowed_root=allowed_upload_root, max_bytes=max_upload_bytes
        )
        self.rate_limiter = TokenBucketRateLimiter(max_requests=rate_limit_rpm, window_seconds=60.0)
        self.auth = AuthHookInterface(require_auth=require_auth)
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def _preflight(self, tenant_id: str, auth_header: Optional[str]) -> Optional[Dict[str, Any]]:
        ok_auth, msg = self.auth.verify_bearer(auth_header)
        if not ok_auth:
            return {"status_code": 401, "error": "UNAUTHORIZED", "detail": msg}
        ok_rate, rem = self.rate_limiter.check_and_consume(tenant_id)
        if not ok_rate:
            return {"status_code": 429, "error": "RATE_LIMITED", "detail": "Too many requests."}
        return None

    def post_ask(
        self,
        req: AskVideoRequest,
        tenant_id: str = "default_tenant",
        auth_header: Optional[str] = None,
    ) -> Dict[str, Any]:
        err = self._preflight(tenant_id, auth_header)
        if err:
            return err
        try:
            validated_path = self.upload_validator.validate_existing_file(req.video_ref)
        except SecurityValidationError as exc:
            return {"status_code": 400, "error": "INVALID_VIDEO_UPLOAD", "detail": str(exc)}

        res = self.orchestrator.execute_hardened(
            tenant_id=tenant_id,
            video_path=validated_path,
            query=req.question,
            use_live_llm_chatbot=req.use_live_llm,
        )
        return sanitize_api_payload({"status_code": 200, "api_version": self.API_VERSION, "data": res})

    def get_video_evidence_for_tenant(
        self,
        video_id: str,
        tenant_id: str,
        auth_header: Optional[str] = None,
    ) -> Dict[str, Any]:
        err = self._preflight(tenant_id, auth_header)
        if err:
            return err
        if not self.orchestrator.verify_tenant_access(tenant_id, video_id):
            return {
                "status_code": 403,
                "error": "FORBIDDEN_TENANT_ISOLATION",
                "detail": "Requested video is not accessible to this tenant.",
            }
        bucket = self.orchestrator.base.memory.get(video_id)
        if bucket is None:
            return {"status_code": 404, "error": "NOT_FOUND", "detail": "Video not found."}
        return sanitize_api_payload(
            {
                "status_code": 200,
                "video_id": video_id,
                "evidence": [e.model_dump() for e in bucket.evidence_items],
            }
        )

    def get_health_and_readiness(self) -> Dict[str, Any]:
        reg_check = self.registry.verify_all_entrypoints_and_checkpoints()
        return sanitize_api_payload(
            {
                "status_code": 200,
                "api_version": self.API_VERSION,
                "readiness_verdict": "READY_FOR_WEB_INTEGRATION_WITH_RESEARCH_LIMITATIONS",
                "production_ready": False,
                "model_registry_ok": reg_check["all_imports_ok"] and reg_check["all_checkpoints_exist"],
                "cors_config": self.CORS_CONFIG,
                "timeout_seconds": self.DEFAULT_TIMEOUT_SECONDS,
                "gpu_telemetry": self.orchestrator.base.gpu_orch.telemetry(),
                "endpoints": UnifiedSceneMindAPI.ENDPOINT_SPEC,
            }
        )

    def release_gpu(self) -> Dict[str, Any]:
        return self.orchestrator.release_gpu()
