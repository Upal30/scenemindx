"""
Phase 6 Unified Temporal Memory (Strict Per-Video Isolation & Expiration).

Stores per-video:
  - Event Memory
  - Object & Track Memory
  - Temporal Relationship Memory
  - Evidence Memory (plus Phase 4 SQLite/JSONL store pointer)
  - Conversational History per video

Guarantees: NEVER mixes evidence or memory across different uploaded videos.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from phase6.schemas.contracts import FusedEvidenceItem


@dataclass
class VideoMemoryBucket:
    video_id: str
    video_duration_seconds: float
    created_epoch: float = field(default_factory=time.time)
    last_accessed_epoch: float = field(default_factory=time.time)
    events: List[Dict[str, Any]] = field(default_factory=list)
    objects: List[Dict[str, Any]] = field(default_factory=list)
    tracks: List[Dict[str, Any]] = field(default_factory=list)
    temporal_relations: List[Dict[str, Any]] = field(default_factory=list)
    evidence_items: List[FusedEvidenceItem] = field(default_factory=list)
    feature_outputs: Dict[str, Any] = field(default_factory=dict)
    conversation_turns: List[Dict[str, str]] = field(default_factory=list)
    evidence_store_path: Optional[str] = None


class UnifiedTemporalMemory:
    """Per-video isolated temporal & evidence memory with TTL expiration."""

    def __init__(self, ttl_seconds: float = 3600.0) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self._buckets: Dict[str, VideoMemoryBucket] = {}

    def purge_expired(self) -> int:
        now = time.time()
        expired = [
            vid
            for vid, b in self._buckets.items()
            if (now - b.last_accessed_epoch) > self.ttl_seconds
        ]
        for vid in expired:
            del self._buckets[vid]
        return len(expired)

    def get_or_create(self, video_id: str, duration_seconds: float = 0.0) -> VideoMemoryBucket:
        self.purge_expired()
        if video_id not in self._buckets:
            self._buckets[video_id] = VideoMemoryBucket(
                video_id=video_id,
                video_duration_seconds=max(0.0, float(duration_seconds)),
            )
        bucket = self._buckets[video_id]
        if duration_seconds > 0.0 and bucket.video_duration_seconds == 0.0:
            bucket.video_duration_seconds = float(duration_seconds)
        bucket.last_accessed_epoch = time.time()
        return bucket

    def get(self, video_id: str) -> Optional[VideoMemoryBucket]:
        self.purge_expired()
        bucket = self._buckets.get(video_id)
        if bucket is not None:
            bucket.last_accessed_epoch = time.time()
        return bucket

    def add_evidence(self, video_id: str, items: List[FusedEvidenceItem]) -> None:
        bucket = self.get_or_create(video_id)
        existing_ids = {e.evidence_id for e in bucket.evidence_items}
        for it in items:
            # Strict per-video isolation guard!
            if it.video_id != video_id:
                raise ValueError(
                    f"Cross-video memory contamination blocked: evidence video_id='{it.video_id}' "
                    f"cannot be stored inside video_id='{video_id}'."
                )
            if it.evidence_id not in existing_ids:
                bucket.evidence_items.append(it)
                existing_ids.add(it.evidence_id)

    def query_evidence_by_time(
        self, video_id: str, start_seconds: float, end_seconds: float
    ) -> List[FusedEvidenceItem]:
        bucket = self.get(video_id)
        if bucket is None:
            return []
        return [
            e
            for e in bucket.evidence_items
            if e.end_seconds >= start_seconds and e.start_seconds <= end_seconds
        ]

    def record_turn(self, video_id: str, user_query: str, assistant_reply: str) -> None:
        bucket = self.get_or_create(video_id)
        bucket.conversation_turns.append(
            {"user": user_query, "assistant": assistant_reply}
        )

    def list_video_ids(self) -> List[str]:
        self.purge_expired()
        return sorted(self._buckets.keys())

    def clear_video(self, video_id: str) -> bool:
        return self._buckets.pop(video_id, None) is not None
