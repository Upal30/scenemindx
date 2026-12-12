"""
Feature 13 — Additive FastAPI Router (/api/v1/rag/*).
Preserves existing auth hooks, rate limiting, tenant isolation, and path sanitization.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional
from fastapi import APIRouter, Header, HTTPException, Query

from feature_13_rag.rag_engine import EvidenceRAGEngine
from feature_13_rag.schemas import RAGAskRequest, RAGIndexRequest, RAGSearchRequest
from phase6.api.unified_api import sanitize_api_payload


def create_rag_router(
    rag_engine: EvidenceRAGEngine,
    preflight_fn: Callable[[str, Optional[str]], None],
    get_cached_analysis_fn: Callable[[str, str], Optional[Dict[str, Any]]],
    get_chatbot_adapter_fn: Callable[[], Optional[Any]],
    gpu_lock: Any,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/rag", tags=["Feature 13 — Evidence-RAG"])

    @router.post("/index")
    def post_rag_index(
        req: RAGIndexRequest,
        x_tenant_id: str = Header(default="default_tenant"),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        preflight_fn(x_tenant_id, authorization)
        payload = req.analysis_payload or get_cached_analysis_fn(req.video_id, x_tenant_id)
        if not payload:
            raise HTTPException(
                status_code=404,
                detail=f"No completed analysis found for video_id '{req.video_id}' under this tenant.",
            )
        res = rag_engine.index_video_analysis(
            video_id=req.video_id,
            analysis_payload=payload,
            tenant_id=x_tenant_id,
            reindex=req.reindex,
        )
        return sanitize_api_payload({"status_code": 200, "index": res.model_dump()})

    @router.post("/search")
    def post_rag_search(
        req: RAGSearchRequest,
        x_tenant_id: str = Header(default="default_tenant"),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        preflight_fn(x_tenant_id, authorization)
        res = rag_engine.search(req, tenant_id=x_tenant_id)
        return sanitize_api_payload({"status_code": 200, **res})

    @router.post("/ask")
    def post_rag_ask(
        req: RAGAskRequest,
        x_tenant_id: str = Header(default="default_tenant"),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        preflight_fn(x_tenant_id, authorization)
        if req.use_live_llm:
            with gpu_lock:
                res = rag_engine.ask(
                    req,
                    tenant_id=x_tenant_id,
                    existing_chatbot_adapter=get_chatbot_adapter_fn(),
                )
        else:
            res = rag_engine.ask(req, tenant_id=x_tenant_id, existing_chatbot_adapter=None)
        return sanitize_api_payload({"status_code": 200, "data": res.model_dump()})

    @router.get("/stats")
    def get_rag_stats(
        video_id: Optional[str] = Query(default=None),
        x_tenant_id: str = Header(default="default_tenant"),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        preflight_fn(x_tenant_id, authorization)
        return sanitize_api_payload(
            {"status_code": 200, "stats": rag_engine.stats(tenant_id=x_tenant_id, video_id=video_id)}
        )

    @router.delete("/videos/{video_id}")
    def delete_rag_video(
        video_id: str,
        x_tenant_id: str = Header(default="default_tenant"),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        preflight_fn(x_tenant_id, authorization)
        res = rag_engine.delete_video(video_id=video_id, tenant_id=x_tenant_id)
        return sanitize_api_payload({"status_code": 200, **res})

    @router.get("/health")
    def get_rag_health() -> Dict[str, Any]:
        return sanitize_api_payload({"status_code": 200, **rag_engine.health()})

    return router
