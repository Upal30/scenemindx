"""
Feature 13 — Unified Evidence-RAG Engine.
Coordinates: Chunker -> CPU MiniLM Embedder -> SQLite Store -> Hybrid Retriever
-> Context Builder -> Existing F12 Generator -> Grounding Validator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from feature_13_rag.chatbot_integration import (
    build_deterministic_rag_answer,
    generate_with_existing_f12,
)
from feature_13_rag.config import AUXILIARY_CAPABILITY_REGISTRATION
from feature_13_rag.context_builder import build_rag_context
from feature_13_rag.embedding_provider import MiniLMCPUEmbedder
from feature_13_rag.evidence_chunker import chunk_analysis_outputs
from feature_13_rag.evidence_store import SQLiteEvidenceStore
from feature_13_rag.grounding_validator import validate_rag_answer
from feature_13_rag.retriever import HybridEvidenceRetriever
from feature_13_rag.schemas import (
    RAGAskRequest,
    RAGAskResponse,
    RAGIndexResult,
    RAGSearchRequest,
    RetrievedEvidence,
)


class EvidenceRAGEngine:
    """Lightweight CPU-indexed Evidence-RAG service for SceneMindX."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.store = SQLiteEvidenceStore(db_path=db_path)
        self.embedder = MiniLMCPUEmbedder()
        self.retriever = HybridEvidenceRetriever(self.store, self.embedder)

    def index_video_analysis(
        self,
        video_id: str,
        analysis_payload: Dict[str, Any],
        tenant_id: str = "default_tenant",
        reindex: bool = False,
    ) -> RAGIndexResult:
        """Index completed SceneMindX analysis outputs into SQLite + FTS5 + MiniLM vectors."""
        # Guard: Do NOT index failed/incomplete envelopes
        if isinstance(analysis_payload, dict) and analysis_payload.get("status") == "ERROR_RECOVERED":
            return RAGIndexResult(
                video_id=video_id,
                tenant_id=tenant_id,
                status="SKIPPED_INCOMPLETE",
                chunks_indexed=0,
                duplicates_skipped=0,
                features_indexed=[],
                indexed_at="",
            )

        chunks = chunk_analysis_outputs(video_id=video_id, analysis_payload=analysis_payload, tenant_id=tenant_id)
        if not chunks:
            return RAGIndexResult(
                video_id=video_id,
                tenant_id=tenant_id,
                status="EMPTY",
                chunks_indexed=0,
                duplicates_skipped=0,
                features_indexed=[],
                indexed_at="",
            )

        texts = [c.description for c in chunks]
        embeddings = self.embedder.embed_texts(texts)
        inserted, skipped, indexed_at = self.store.upsert_chunks(
            chunks=chunks,
            embeddings=embeddings,
            replace_video=reindex,
        )
        features = sorted({c.feature_id for c in chunks})
        return RAGIndexResult(
            video_id=video_id,
            tenant_id=tenant_id,
            status="READY",
            chunks_indexed=inserted,
            duplicates_skipped=skipped,
            features_indexed=features,
            indexed_at=indexed_at,
        )

    def search(
        self,
        req: RAGSearchRequest,
        tenant_id: str = "default_tenant",
    ) -> Dict[str, Any]:
        results, bilingual_note = self.retriever.search(req, tenant_id=tenant_id)
        return {
            "query": req.query,
            "video_id": req.video_id,
            "total_results": len(results),
            "bilingual_retrieval_note": bilingual_note,
            "results": [r.model_dump() for r in results],
        }

    def ask(
        self,
        req: RAGAskRequest,
        tenant_id: str = "default_tenant",
        existing_chatbot_adapter: Optional[Any] = None,
    ) -> RAGAskResponse:
        stages: List[Dict[str, Any]] = [
            {"stage": "VIDEO_ANALYSIS", "status": "DONE"},
            {"stage": "EVIDENCE_INDEXING", "status": "DONE"},
        ]
        # 1. Retrieve relevant evidence chunks on CPU
        search_req = RAGSearchRequest(
            query=req.query,
            video_id=req.video_id,
            top_k=req.top_k,
            include_forensics=req.include_forensics,
            min_score=0.05,
        )
        retrieved, bilingual_note = self.retriever.search(search_req, tenant_id=tenant_id)
        stages.append({"stage": "SEMANTIC_RETRIEVAL", "status": "DONE", "count": len(retrieved)})

        # 2. Construct concise untrusted-data context
        ctx = build_rag_context(req.video_id, retrieved)
        stages.append({"stage": "CONTEXT_CONSTRUCTION", "status": "DONE", "chunks": ctx["retrieved_count"]})

        # 3. Generate via existing F12 Qwen3-1.7B (sequential GPU) or grounded CPU synthesizer
        direct, detailed, backend = generate_with_existing_f12(
            query=req.query,
            context_payload=ctx,
            retrieved=retrieved,
            language=req.language,
            use_live_llm=req.use_live_llm,
            existing_chatbot_adapter=existing_chatbot_adapter,
        )
        stages.append({"stage": "F12_GENERATION", "status": "DONE", "backend": backend})

        # 4. Validate grounding; fallback deterministically if any violation occurs
        grounding = validate_rag_answer(direct, retrieved)
        if not grounding.passed:
            direct, detailed = build_deterministic_rag_answer(req.query, retrieved, req.language)
            grounding = validate_rag_answer(direct, retrieved)
            grounding.fallback_used = True
            backend = "f13_deterministic_grounding_fallback"
        stages.append({"stage": "GROUNDING_VALIDATION", "status": "DONE", "passed": grounding.passed})
        stages.append({"stage": "FINAL_ANSWER", "status": "DONE"})

        timestamps = [
            {
                "chunk_id": r.chunk.chunk_id,
                "feature_id": r.chunk.feature_id,
                "event_id": r.chunk.event_id,
                "object_id": r.chunk.object_id,
                "start_timestamp": r.chunk.start_timestamp,
                "end_timestamp": r.chunk.end_timestamp,
                "label": r.chunk.caption or r.chunk.description[:80],
            }
            for r in retrieved
            if r.chunk.start_timestamp is not None
        ]
        src_features = sorted({r.chunk.feature_id for r in retrieved})

        uncertainty = (
            "সতর্কতা: পুনরুদ্ধারকৃত স্কোরগুলো আন-ক্যালিব্রেটেড মডেল অনুমান; চূড়ান্ত সিদ্ধান্তের জন্য মানুষের যাচাইকরণ প্রয়োজন।"
            if req.language == "bn"
            else "Retrieved model scores (except F02 & F10 proxy) are uncalibrated raw scores; candidate evidence is not human-verified proof."
        )
        limitations = [
            "F13 retrieves only from analyzed structured outputs stored in SQLite; it does not re-scan raw video pixels.",
            "Cached all-MiniLM-L6-v2 is English-centric (Bengali queries use verified lexicon expansion + FTS5 hybrid search).",
            "Temporal order does not establish causality; F11 MARS forensic attribution is isolated unless explicitly included.",
        ]

        return RAGAskResponse(
            mode=req.mode,
            video_id=req.video_id,
            language=req.language,
            direct_answer=direct,
            detailed_explanation=detailed,
            supporting_evidence=retrieved,
            relevant_timestamps=timestamps,
            source_features=src_features,
            uncertainty=uncertainty,
            limitations=limitations,
            grounding=grounding,
            generator_backend=backend,
            bilingual_retrieval_note=bilingual_note,
            pipeline_stages=stages,
        )

    def stats(self, tenant_id: str, video_id: Optional[str] = None) -> Dict[str, Any]:
        return self.store.get_stats(tenant_id=tenant_id, video_id=video_id)

    def delete_video(self, video_id: str, tenant_id: str) -> Dict[str, Any]:
        deleted = self.store.delete_video(video_id=video_id, tenant_id=tenant_id)
        return {"video_id": video_id, "tenant_id": tenant_id, "deleted_chunks": deleted}

    def health(self) -> Dict[str, Any]:
        return {
            "status": "HEALTHY",
            "capability": AUXILIARY_CAPABILITY_REGISTRATION,
            "embedder_device": "cpu",
            "embedding_dim": self.embedder.dim,
            "sqlite_ready": self.store.db_path.exists(),
        }
