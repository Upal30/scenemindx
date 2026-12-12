"""
Part 12 — Per-Session Conversation Memory with Strict Multi-Video Isolation.
Never mixes events, tracks, or evidence across different videos.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SessionVideoMemory:
    session_id: str
    video_id: str
    language: str = "en"
    turns: List[Dict[str, Any]] = field(default_factory=list)
    last_referenced_event_id: Optional[str] = None
    last_referenced_track_id: Optional[str] = None
    last_events_snapshot: List[Dict[str, Any]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


class ConversationMemoryStore:
    """Strictly video-isolated session memory with TTL expiration."""

    def __init__(self, ttl_seconds: float = 3600.0, max_turns: int = 12) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_turns = max_turns
        self._sessions: Dict[str, SessionVideoMemory] = {}

    def _purge_expired(self) -> None:
        now = time.time()
        expired = [k for k, v in self._sessions.items() if now - v.updated_at > self.ttl_seconds]
        for k in expired:
            del self._sessions[k]

    def get_or_reset_for_video(self, session_id: str, video_id: str, language: str = "en") -> SessionVideoMemory:
        """
        Return memory for (session_id, video_id).
        CRITICAL ISOLATION: If session switched to a NEW video_id, discard stale video context!
        """
        self._purge_expired()
        existing = self._sessions.get(session_id)
        if existing is None or existing.video_id != video_id:
            mem = SessionVideoMemory(session_id=session_id, video_id=video_id, language=language)
            self._sessions[session_id] = mem
            return mem
        existing.updated_at = time.time()
        return existing

    def record_turn(
        self,
        session_id: str,
        video_id: str,
        user_query: str,
        assistant_answer: str,
        intent: str,
        language: str,
        referenced_event_id: Optional[str] = None,
        referenced_track_id: Optional[str] = None,
        events_snapshot: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        mem = self.get_or_reset_for_video(session_id, video_id, language)
        mem.language = language
        if referenced_event_id:
            mem.last_referenced_event_id = referenced_event_id
        if referenced_track_id:
            mem.last_referenced_track_id = referenced_track_id
        if events_snapshot is not None:
            mem.last_events_snapshot = list(events_snapshot)
        mem.turns.append(
            {
                "user": user_query,
                "assistant": assistant_answer[:700],
                "intent": intent,
                "language": language,
                "timestamp": time.time(),
            }
        )
        if len(mem.turns) > self.max_turns:
            mem.turns = mem.turns[-self.max_turns :]
        mem.updated_at = time.time()

    def clear_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
