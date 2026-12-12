"""
Phase 4 Visual Evidence Store (SQLite + JSONL).

Preserves every required visual evidence field without duplicating full video files:
  - video_id, video_sha256, frame_id, original_timestamp
  - event_id, event_category, event_description
  - object_ids, track_ids, bounding_boxes
  - action_predictions, caption_references
  - model_provenance, confidence, uncertainty

Supports indexed retrieval by:
  - timestamp range
  - event_id
  - object_id (detection/class)
  - track_id
  - event_category
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import uuid

from pydantic import BaseModel, Field


class VisualEvidenceRecord(BaseModel):
    evidence_id: str = Field(default_factory=lambda: f"vev_{uuid.uuid4().hex[:10]}")
    video_id: str
    video_sha256: str
    frame_id: int = Field(..., ge=0)
    original_timestamp: float = Field(..., ge=0.0)
    event_id: str
    event_category: str = "general_event"
    event_description: str
    object_ids: List[str] = Field(default_factory=list)
    track_ids: List[str] = Field(default_factory=list)
    bounding_boxes: List[List[float]] = Field(default_factory=list)
    action_predictions: List[Dict[str, Any]] = Field(default_factory=list)
    caption_references: List[str] = Field(default_factory=list)
    model_provenance: List[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty: float = Field(..., ge=0.0, le=1.0)


class VisualEvidenceStore:
    """SQLite + JSONL visual evidence repository with fast indexed queries."""

    def __init__(self, sqlite_path: str | Path, jsonl_path: Optional[str | Path] = None) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = Path(jsonl_path) if jsonl_path else self.sqlite_path.with_suffix(".jsonl")
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.sqlite_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS visual_evidence (
                    evidence_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    video_sha256 TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    original_timestamp REAL NOT NULL,
                    event_id TEXT NOT NULL,
                    event_category TEXT NOT NULL,
                    event_description TEXT NOT NULL,
                    object_ids_json TEXT NOT NULL,
                    track_ids_json TEXT NOT NULL,
                    bounding_boxes_json TEXT NOT NULL,
                    action_predictions_json TEXT NOT NULL,
                    caption_references_json TEXT NOT NULL,
                    model_provenance_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    uncertainty REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_vev_ts ON visual_evidence(video_id, original_timestamp);
                CREATE INDEX IF NOT EXISTS idx_vev_event ON visual_evidence(event_id);
                CREATE INDEX IF NOT EXISTS idx_vev_cat ON visual_evidence(event_category);
                """
            )

    def insert_many(self, records: Sequence[VisualEvidenceRecord]) -> int:
        if not records:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO visual_evidence VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                [
                    (
                        r.evidence_id,
                        r.video_id,
                        r.video_sha256,
                        r.frame_id,
                        r.original_timestamp,
                        r.event_id,
                        r.event_category,
                        r.event_description,
                        json.dumps(r.object_ids),
                        json.dumps(r.track_ids),
                        json.dumps(r.bounding_boxes),
                        json.dumps(r.action_predictions),
                        json.dumps(r.caption_references),
                        json.dumps(r.model_provenance),
                        r.confidence,
                        r.uncertainty,
                    )
                    for r in records
                ],
            )
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            for r in records:
                fh.write(r.model_dump_json() + "\n")
        return len(records)

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> VisualEvidenceRecord:
        return VisualEvidenceRecord(
            evidence_id=row["evidence_id"],
            video_id=row["video_id"],
            video_sha256=row["video_sha256"],
            frame_id=int(row["frame_id"]),
            original_timestamp=float(row["original_timestamp"]),
            event_id=row["event_id"],
            event_category=row["event_category"],
            event_description=row["event_description"],
            object_ids=json.loads(row["object_ids_json"]),
            track_ids=json.loads(row["track_ids_json"]),
            bounding_boxes=json.loads(row["bounding_boxes_json"]),
            action_predictions=json.loads(row["action_predictions_json"]),
            caption_references=json.loads(row["caption_references_json"]),
            model_provenance=json.loads(row["model_provenance_json"]),
            confidence=float(row["confidence"]),
            uncertainty=float(row["uncertainty"]),
        )

    def query_by_timestamp(
        self, start_seconds: float, end_seconds: float, video_id: Optional[str] = None
    ) -> List[VisualEvidenceRecord]:
        sql = "SELECT * FROM visual_evidence WHERE original_timestamp >= ? AND original_timestamp <= ?"
        params: List[Any] = [float(start_seconds), float(end_seconds)]
        if video_id:
            sql += " AND video_id = ?"
            params.append(video_id)
        sql += " ORDER BY original_timestamp ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def query_by_event_id(self, event_id: str) -> List[VisualEvidenceRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM visual_evidence WHERE event_id = ? ORDER BY original_timestamp ASC",
                (event_id,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def query_by_event_category(self, event_category: str) -> List[VisualEvidenceRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM visual_evidence WHERE event_category = ? ORDER BY original_timestamp ASC",
                (event_category,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def query_by_object_id(self, object_id: str) -> List[VisualEvidenceRecord]:
        needle = f'"{object_id}"'
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM visual_evidence WHERE object_ids_json LIKE ? ORDER BY original_timestamp ASC",
                (f"%{needle}%",),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def query_by_track_id(self, track_id: str) -> List[VisualEvidenceRecord]:
        needle = f'"{track_id}"'
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM visual_evidence WHERE track_ids_json LIKE ? ORDER BY original_timestamp ASC",
                (f"%{needle}%",),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM visual_evidence").fetchone()
        return int(row["cnt"]) if row else 0
