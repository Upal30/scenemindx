"""
Feature 13 — Persistent SQLite + FTS5 + NumPy Vector Evidence Store.

Provides:
  - Persistent SQLite storage of chunks, metadata, and float32 embedding blobs.
  - SQLite FTS5 full-text keyword index for hybrid retrieval.
  - Strict tenant_id & video_id isolation (no unauthorized cross-tenant retrieval).
  - Create / Update / Reindex / Delete / Duplicate detection / Index statistics.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
import numpy as np

from feature_13_rag.config import RAG_SQLITE_PATH
from feature_13_rag.schemas import EvidenceChunk


class SQLiteEvidenceStore:
    """Lightweight persistent SQLite + FTS5 evidence & embedding store."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else RAG_SQLITE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evidence_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    feature_id TEXT NOT NULL,
                    event_id TEXT,
                    object_id TEXT,
                    track_id TEXT,
                    start_timestamp REAL,
                    end_timestamp REAL,
                    description TEXT NOT NULL,
                    caption TEXT,
                    relationship_type TEXT,
                    evidence_category TEXT NOT NULL,
                    source_reference TEXT NOT NULL,
                    raw_score REAL,
                    calibration_status TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    model_provenance TEXT NOT NULL,
                    is_forensic INTEGER NOT NULL DEFAULT 0,
                    embedding BLOB NOT NULL,
                    indexed_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ev_tenant_video ON evidence_chunks(tenant_id, video_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ev_feature ON evidence_chunks(feature_id)"
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(
                    chunk_id UNINDEXED,
                    video_id UNINDEXED,
                    tenant_id UNINDEXED,
                    description,
                    caption,
                    relationship_type,
                    model_provenance
                )
                """
            )
            conn.commit()

    def upsert_chunks(
        self,
        chunks: List[EvidenceChunk],
        embeddings: np.ndarray,
        replace_video: bool = False,
    ) -> Tuple[int, int, str]:
        """Store chunks & float32 embeddings. Returns (inserted_count, duplicates_skipped, indexed_at)."""
        now_iso = datetime.now(timezone.utc).isoformat()
        if not chunks:
            return 0, 0, now_iso

        inserted = 0
        skipped = 0
        with self._lock, self._connect() as conn:
            if replace_video:
                vid = chunks[0].video_id
                tid = chunks[0].tenant_id
                conn.execute(
                    "DELETE FROM evidence_chunks WHERE video_id = ? AND tenant_id = ?",
                    (vid, tid),
                )
                conn.execute(
                    "DELETE FROM evidence_fts WHERE video_id = ? AND tenant_id = ?",
                    (vid, tid),
                )

            for chunk, vec in zip(chunks, embeddings):
                exists = conn.execute(
                    "SELECT 1 FROM evidence_chunks WHERE chunk_id = ?", (chunk.chunk_id,)
                ).fetchone()
                if exists:
                    skipped += 1
                    continue
                blob = np.asarray(vec, dtype=np.float32).tobytes()
                conn.execute(
                    """
                    INSERT INTO evidence_chunks (
                        chunk_id, video_id, tenant_id, feature_id, event_id, object_id, track_id,
                        start_timestamp, end_timestamp, description, caption, relationship_type,
                        evidence_category, source_reference, raw_score, calibration_status,
                        verification_status, model_provenance, is_forensic, embedding, indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.video_id,
                        chunk.tenant_id,
                        chunk.feature_id,
                        chunk.event_id,
                        chunk.object_id,
                        chunk.track_id,
                        chunk.start_timestamp,
                        chunk.end_timestamp,
                        chunk.description,
                        chunk.caption,
                        chunk.relationship_type,
                        chunk.evidence_category,
                        chunk.source_reference,
                        chunk.raw_score,
                        chunk.calibration_status,
                        chunk.verification_status,
                        chunk.model_provenance,
                        1 if chunk.is_forensic else 0,
                        blob,
                        now_iso,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO evidence_fts (
                        chunk_id, video_id, tenant_id, description, caption, relationship_type, model_provenance
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.video_id,
                        chunk.tenant_id,
                        chunk.description,
                        chunk.caption or "",
                        chunk.relationship_type or "",
                        chunk.model_provenance,
                    ),
                )
                inserted += 1
            conn.commit()
        return inserted, skipped, now_iso

    def delete_video(self, video_id: str, tenant_id: str) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM evidence_chunks WHERE video_id = ? AND tenant_id = ?",
                (video_id, tenant_id),
            )
            conn.execute(
                "DELETE FROM evidence_fts WHERE video_id = ? AND tenant_id = ?",
                (video_id, tenant_id),
            )
            conn.commit()
            return int(cur.rowcount)

    def load_filtered_candidates(
        self,
        tenant_id: str,
        video_id: Optional[str] = None,
        feature_id: Optional[str] = None,
        event_id: Optional[str] = None,
        object_id: Optional[str] = None,
        start_after: Optional[float] = None,
        end_before: Optional[float] = None,
        include_forensics: bool = False,
    ) -> Tuple[List[EvidenceChunk], np.ndarray]:
        clauses = ["tenant_id = ?"]
        params: List[Any] = [tenant_id]

        if video_id:
            clauses.append("video_id = ?")
            params.append(video_id)
        if feature_id:
            clauses.append("feature_id = ?")
            params.append(feature_id.zfill(2))
        if event_id:
            clauses.append("event_id = ?")
            params.append(event_id)
        if object_id:
            clauses.append("(object_id = ? OR track_id = ?)")
            params.extend([object_id, object_id])
        if start_after is not None:
            clauses.append("(end_timestamp IS NULL OR end_timestamp >= ?)")
            params.append(start_after)
        if end_before is not None:
            clauses.append("(start_timestamp IS NULL OR start_timestamp <= ?)")
            params.append(end_before)
        if not include_forensics:
            clauses.append("is_forensic = 0")

        sql = f"SELECT * FROM evidence_chunks WHERE {' AND '.join(clauses)}"
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return [], np.zeros((0, 384), dtype=np.float32)

        chunks: List[EvidenceChunk] = []
        vecs: List[np.ndarray] = []
        for r in rows:
            chunks.append(
                EvidenceChunk(
                    chunk_id=r["chunk_id"],
                    video_id=r["video_id"],
                    tenant_id=r["tenant_id"],
                    feature_id=r["feature_id"],
                    event_id=r["event_id"],
                    object_id=r["object_id"],
                    track_id=r["track_id"],
                    start_timestamp=r["start_timestamp"],
                    end_timestamp=r["end_timestamp"],
                    description=r["description"],
                    caption=r["caption"],
                    relationship_type=r["relationship_type"],
                    evidence_category=r["evidence_category"],
                    source_reference=r["source_reference"],
                    raw_score=r["raw_score"],
                    calibration_status=r["calibration_status"],
                    verification_status=r["verification_status"],
                    model_provenance=r["model_provenance"],
                    is_forensic=bool(r["is_forensic"]),
                )
            )
            vecs.append(np.frombuffer(r["embedding"], dtype=np.float32))
        return chunks, np.vstack(vecs).astype(np.float32)

    def fts_keyword_scores(
        self,
        query: str,
        tenant_id: str,
        video_id: Optional[str] = None,
    ) -> Dict[str, float]:
        """Return normalized keyword match scores in [0, 1] using SQLite FTS5."""
        import re

        tokens = [t for t in re.findall(r"[A-Za-z0-9\u0980-\u09FF]+", query) if len(t) > 1]
        if not tokens:
            return {}
        fts_expr = " OR ".join(f'"{t}"' for t in tokens[:10])
        clauses = ["evidence_fts MATCH ?", "tenant_id = ?"]
        params: List[Any] = [fts_expr, tenant_id]
        if video_id:
            clauses.append("video_id = ?")
            params.append(video_id)
        sql = f"SELECT chunk_id, bm25(evidence_fts) AS rank FROM evidence_fts WHERE {' AND '.join(clauses)} LIMIT 50"
        scores: Dict[str, float] = {}
        try:
            with self._lock, self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
            for r in rows:
                # bm25 in SQLite is negative (closer to -inf = better) -> map smoothly to (0, 1]
                raw = abs(float(r["rank"]))
                scores[str(r["chunk_id"])] = round(min(1.0, 1.0 / (1.0 + 0.15 * raw) + 0.25), 4)
        except Exception:
            return {}
        return scores

    def get_stats(self, tenant_id: str, video_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            if video_id:
                rows = conn.execute(
                    "SELECT feature_id, indexed_at FROM evidence_chunks WHERE tenant_id = ? AND video_id = ?",
                    (tenant_id, video_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT video_id, feature_id, indexed_at FROM evidence_chunks WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchall()

            videos = (
                [video_id]
                if (video_id and rows)
                else sorted({r["video_id"] for r in rows}) if (not video_id and rows) else []
            )
            features = sorted({r["feature_id"] for r in rows})
            last_indexed = max((r["indexed_at"] for r in rows), default=None)
            return {
                "tenant_id": tenant_id,
                "video_id": video_id,
                "indexed": len(rows) > 0,
                "total_chunks": len(rows),
                "indexed_videos_count": len(videos),
                "indexed_video_ids": videos,
                "indexed_features": features,
                "indexed_feature_count": len(features),
                "last_indexed_at": last_indexed,
            }
