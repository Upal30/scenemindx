"""
Feature 13 — Hybrid Evidence Retriever (CPU MiniLM Cosine + SQLite FTS5 Keyword + Metadata Filters).
Strictly enforces tenant_id isolation and F11 forensic isolation by default.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from feature_13_rag.embedding_provider import MiniLMCPUEmbedder, preprocess_bilingual_query
from feature_13_rag.evidence_store import SQLiteEvidenceStore
from feature_13_rag.schemas import RAGSearchRequest, RetrievedEvidence


class HybridEvidenceRetriever:
    """CPU-only hybrid dense + keyword retriever over SQLiteEvidenceStore."""

    def __init__(
        self,
        store: SQLiteEvidenceStore,
        embedder: MiniLMCPUEmbedder,
        vector_weight: float = 0.72,
        keyword_weight: float = 0.28,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight

    def search(
        self,
        req: RAGSearchRequest,
        tenant_id: str = "default_tenant",
    ) -> Tuple[List[RetrievedEvidence], Optional[str]]:
        chunks, matrix = self.store.load_filtered_candidates(
            tenant_id=tenant_id,
            video_id=req.video_id,
            feature_id=req.feature_id,
            event_id=req.event_id,
            object_id=req.object_id,
            start_after=req.start_after,
            end_before=req.end_before,
            include_forensics=req.include_forensics,
        )
        if not chunks:
            return [], None

        expanded_q, bilingual_note = preprocess_bilingual_query(req.query)
        q_vec, _ = self.embedder.embed_query(req.query)
        vec_sims = (matrix @ q_vec).astype(np.float32)  # Both L2-normalized -> cosine similarity

        kw_scores = self.store.fts_keyword_scores(
            query=expanded_q,
            tenant_id=tenant_id,
            video_id=req.video_id,
        )

        ranked: List[RetrievedEvidence] = []
        for idx, chunk in enumerate(chunks):
            vs = float(vec_sims[idx])
            ks = float(kw_scores.get(chunk.chunk_id, 0.0))
            combined = self.vector_weight * max(0.0, vs) + self.keyword_weight * ks
            if combined >= req.min_score:
                ranked.append(
                    RetrievedEvidence(
                        chunk=chunk,
                        vector_score=round(vs, 4),
                        keyword_score=round(ks, 4),
                        combined_score=round(combined, 4),
                    )
                )

        ranked.sort(key=lambda r: r.combined_score, reverse=True)
        return ranked[: req.top_k], bilingual_note
