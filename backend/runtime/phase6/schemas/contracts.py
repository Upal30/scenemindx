"""Strict Pydantic v2 Contracts for Phase 6 Unified SceneMindX Intelligence."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class RequestMode(str, Enum):
    SINGLE_FEATURE = "SINGLE_FEATURE"
    MULTI_FEATURE = "MULTI_FEATURE"
    FULL_ANALYSIS = "FULL_ANALYSIS"
    HYPOTHESIS_INVESTIGATION = "HYPOTHESIS_INVESTIGATION"
    CONVERSATIONAL_FOLLOWUP = "CONVERSATIONAL_FOLLOWUP"


class QueryLanguage(str, Enum):
    ENGLISH = "en"
    BENGALI = "bn"
    MIXED = "mixed"


class ExecutionStep(BaseModel):
    step_order: int
    feature_id: str
    feature_name: str
    gpu_stage: str  # perception | forensics_mars | chatbot_qwen | cpu_reasoning
    depends_on: List[str] = Field(default_factory=list)
    reason: str = ""


class ExecutionPlan(BaseModel):
    plan_id: str
    query: str
    detected_language: QueryLanguage = QueryLanguage.ENGLISH
    request_mode: RequestMode
    detected_intents: List[str] = Field(default_factory=list)
    selected_features: List[str] = Field(default_factory=list)
    steps: List[ExecutionStep] = Field(default_factory=list)
    routing_confidence: float = Field(..., ge=0.0, le=1.0)
    fallback_used: bool = False
    validated_against_manifest: bool = True
    warnings: List[str] = Field(default_factory=list)


class UnifiedGraphRelation(str, Enum):
    BEFORE = "BEFORE"
    AFTER = "AFTER"
    OVERLAPS = "OVERLAPS"
    PARTICIPATES_IN = "PARTICIPATES_IN"
    TRACKED_AS = "TRACKED_AS"
    ASSOCIATED_WITH = "ASSOCIATED_WITH"
    INTERACTION_CANDIDATE = "INTERACTION_CANDIDATE"
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"


class UnifiedGraphNode(BaseModel):
    node_id: str
    node_type: str  # event | object | track | actor | action | evidence
    label: str
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    source_features: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class UnifiedGraphEdge(BaseModel):
    source_id: str
    target_id: str
    relation: UnifiedGraphRelation
    is_verified: bool = False  # Strictly keeps candidate vs verified relationships separate!
    confidence: float = Field(..., ge=0.0, le=1.0)
    source_feature: str
    evidence_ids: List[str] = Field(default_factory=list)
    disclaimer: str = (
        "Candidate visual/temporal link; temporal order does not prove causality and "
        "object co-occurrence does not prove interaction."
    )


class FusedEvidenceItem(BaseModel):
    evidence_id: str
    video_id: str
    source_feature: str
    source_model: str
    evidence_kind: str  # event_visual | object_track | action_clip | hdeap_support | hdeap_counter | mars_manipulation
    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., gt=0.0)
    description: str
    model_confidence: float = Field(..., ge=0.0, le=1.0)
    polarity: str = "SUPPORTING"  # SUPPORTING | POTENTIAL_COUNTER | VERIFIED_CONTRADICTION | MANIPULATION_SIGNAL | NEUTRAL
    requires_human_verification: bool = True
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ModelConfidenceEntry(BaseModel):
    feature_id: str
    model_name: str
    raw_confidence: float = Field(..., ge=0.0, le=1.0)
    is_calibrated: bool = False
    calibration_note: str = "Uncalibrated raw model score (no held-out calibration dataset)."


class ConfidenceAssessment(BaseModel):
    model_confidences: List[ModelConfidenceEntry] = Field(default_factory=list)
    evidence_completeness: float = Field(..., ge=0.0, le=1.0)
    missing_features: List[str] = Field(default_factory=list)
    conflicting_signals: List[str] = Field(default_factory=list)
    uncertainty_reasons: List[str] = Field(default_factory=list)
    overall_reliability_band: str = "LOW"  # LOW | MODERATE | HIGH_REQUIRES_VERIFICATION
    is_statistically_calibrated: bool = False
    calibration_disclaimer: str = (
        "Individual model confidences are preserved separately and are NOT statistically calibrated."
    )


class ManipulationAnalysisResult(BaseModel):
    """Feature 11 MARS output kept strictly separate from semantic event evidence."""

    video_id: str
    available: bool
    video_fake_probability: Optional[float] = None
    frame_contributions: List[float] = Field(default_factory=list)
    patch_attribution_shape: Optional[List[int]] = None  # [num_frames, 24, 24]
    suspicious_timestamps: List[Tuple[float, float]] = Field(default_factory=list)
    spatial_hotspots: List[Dict[str, Any]] = Field(default_factory=list)
    model_provenance: str = "feature_11_partial_ai_manipulation_localizer_v6.onnx (MARS)"
    epistemic_disclaimer: str = (
        "A suspicious MARS manipulation score is a forensic indicator only and is NOT proof of manipulation."
    )
    error: Optional[str] = None


class JobRecord(BaseModel):
    job_id: str
    video_id: str
    status: str = "COMPLETED"  # PENDING | RUNNING | COMPLETED | FAILED
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    result_summary: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
