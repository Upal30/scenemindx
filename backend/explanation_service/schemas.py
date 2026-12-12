"""Strict Pydantic v2 schemas for the independent SceneMindX Explanation Engine."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ExplanationMode(str, Enum):
    QUICK = "QUICK_EXPLANATION"
    DETAILED = "DETAILED_INVESTIGATION"


class ExplanationLanguage(str, Enum):
    EN = "en"
    BN = "bn"


class EvidenceReferenceItem(BaseModel):
    ref_type: str  # event | object | relation | evidence | forensic
    entity_id: str
    label: str
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    relation: Optional[str] = None
    source_feature: Optional[str] = None
    raw_score: Optional[float] = None
    is_calibrated: bool = False


class GroundingAuditResult(BaseModel):
    passed: bool
    provider_used: str
    fallback_triggered: bool = False
    violations: List[str] = Field(default_factory=list)
    verified_event_ids: List[str] = Field(default_factory=list)
    verified_track_ids: List[str] = Field(default_factory=list)


class ExplanationRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    question: Optional[str] = None
    language: ExplanationLanguage = ExplanationLanguage.EN
    mode: ExplanationMode = ExplanationMode.DETAILED
    focus_event_id: Optional[str] = None
    focus_track_id: Optional[str] = None
    analysis_payload: Dict[str, Any] = Field(default_factory=dict)


class ExplanationResponse(BaseModel):
    video_id: str
    language: ExplanationLanguage
    mode: ExplanationMode
    provider_name: str
    # Required 7-section explanation structure
    quick_summary: str
    detailed_analysis: List[str] = Field(default_factory=list)
    evidence_breakdown: List[EvidenceReferenceItem] = Field(default_factory=list)
    why_generated: List[str] = Field(default_factory=list)
    confidence_and_uncertainty: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    suggested_followups: List[str] = Field(default_factory=list)
    grounding_audit: GroundingAuditResult
