"""
Strict Pydantic v2 Schemas for Phase 3 Shared Temporal Intelligence Engine.

Covers:
  - Shared Evidence Reference System (traceable to original video timestamps & frames)
  - Temporal Event Tokens (CLIP + R3D-18 + MiniLM + object/tracklet provenance)
  - Event Pair Relationships (BEFORE, AFTER, OVERLAPS, CO_OCCURS, INTERACTS, UNKNOWN)
  - Shared Temporal Relation Graph
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, model_validator


class EventRelationType(str, Enum):
    """Supported temporal and relational event-pair categories (non-causal)."""

    BEFORE = "BEFORE"
    AFTER = "AFTER"
    OVERLAPS = "OVERLAPS"
    CO_OCCURS = "CO_OCCURS"
    INTERACTS = "INTERACTS"
    UNKNOWN = "UNKNOWN"


class EvidenceReference(BaseModel):
    """Traceable pointer back to original video timestamps, frames, and objects."""

    evidence_id: str
    video_id: str
    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., gt=0.0)
    frame_indices: List[int] = Field(default_factory=list)
    object_labels: List[str] = Field(default_factory=list)
    track_ids: List[str] = Field(default_factory=list)
    source_models: List[str] = Field(default_factory=list)
    note: str = ""

    @model_validator(mode="after")
    def _check_bounds(self) -> "EvidenceReference":
        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                f"EvidenceReference end_seconds ({self.end_seconds}) must exceed "
                f"start_seconds ({self.start_seconds})."
            )
        return self


class TemporalEventToken(BaseModel):
    """Unified event token shared across Features 02, 03, and 07."""

    event_id: str
    description: str
    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., gt=0.0)
    norm_start: float = Field(..., ge=0.0, le=1.0)
    norm_end: float = Field(..., ge=0.0, le=1.0)
    duration_seconds: float = Field(..., gt=0.0)
    related_objects: List[str] = Field(default_factory=list)
    track_ids: List[str] = Field(default_factory=list)
    proposal_source: str = "shared_temporal_engine"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    evidence_ref: EvidenceReference

    @model_validator(mode="after")
    def _check_times(self) -> "TemporalEventToken":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("TemporalEventToken end_seconds must exceed start_seconds.")
        return self


class EventRelationEdge(BaseModel):
    """Directed or symmetric relationship between two events (never claims proven causality)."""

    source_event_id: str
    target_event_id: str
    relation: EventRelationType
    confidence: float = Field(..., ge=0.0, le=1.0)
    temporal_gap_seconds: float = 0.0
    overlap_iou: float = Field(default=0.0, ge=0.0, le=1.0)
    shared_objects: List[str] = Field(default_factory=list)
    visual_similarity: float = 0.0
    motion_continuity: float = 0.0
    dependency_hypothesis: Optional[str] = None
    causal_disclaimer: str = (
        "Temporal ordering or visual co-occurrence does NOT prove causality."
    )
    evidence_ref: EvidenceReference
    rationale: str = ""


class TemporalRelationGraph(BaseModel):
    """Structured graph of events and temporal/relational edges for a video."""

    video_id: str
    video_duration_seconds: float
    events: List[TemporalEventToken] = Field(default_factory=list)
    edges: List[EventRelationEdge] = Field(default_factory=list)
    model_status: str = "PRETRAINED_UNFINE_TUNED_TEMPORAL_ARCHITECTURE"
    summary: Dict[str, Any] = Field(default_factory=dict)
