"""Strict Pydantic v2 schemas for Phase 2 Research-Grade HDEAP (Modules A–H)."""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from shared_engine.schemas import HypothesisStatus


class EvidenceCategory(str, Enum):
    SUPPORTING = "SUPPORTING"
    POTENTIAL_COUNTER_EVIDENCE = "POTENTIAL_COUNTER_EVIDENCE"
    VERIFIED_CONTRADICTION = "VERIFIED_CONTRADICTION"
    IRRELEVANT = "IRRELEVANT"
    INSUFFICIENT = "INSUFFICIENT"


class StoppingReason(str, Enum):
    CONTINUE = "CONTINUE"
    SUFFICIENT_SUPPORTING_EVIDENCE = "SUFFICIENT_SUPPORTING_EVIDENCE"
    VERIFIED_CONTRADICTION = "VERIFIED_CONTRADICTION"
    NO_MORE_INFORMATIVE_CANDIDATES = "NO_MORE_INFORMATIVE_CANDIDATES"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    EXCESSIVE_UNCERTAINTY = "EXCESSIVE_UNCERTAINTY"


# ---------- Module A: Structured Hypothesis ----------
class StructuredHypothesis(BaseModel):
    raw_hypothesis: str
    question: str = ""
    main_actor: Optional[str] = None
    action: Optional[str] = None
    target_object: Optional[str] = None
    expected_visual_evidence: List[str] = Field(default_factory=list)
    temporal_conditions: List[str] = Field(default_factory=list)
    supporting_criteria: List[str] = Field(default_factory=list)
    conflicting_observations: List[str] = Field(default_factory=list)
    parser_backend: str = "rule_based_fallback"
    text_only_disclaimer: str = (
        "Parsed from hypothesis text only; Qwen3-1.7B has NOT observed any video frames."
    )


# ---------- Module B: Multi-Scale Candidate ----------
class EvidenceCandidate(BaseModel):
    candidate_id: str
    start_seconds: float
    end_seconds: float
    norm_start: float
    norm_end: float
    duration_fraction: float
    scale_source: str  # "fine_16bin" | "mid_16bin" | "event_proposal" | "object_track_span"
    visual_similarity: float
    expected_evidence_similarity: float
    conflicting_visual_similarity: float = 0.0
    matched_conflict_text: Optional[str] = None
    motion_consistency: float
    semantic_relevance: float
    object_participation: float
    temporal_context_contrast: float
    v10_ranker_score: Optional[float] = None
    v8_discriminative_score: Optional[float] = None
    detected_objects: List[str] = Field(default_factory=list)
    overlapping_event_ids: List[str] = Field(default_factory=list)
    model_provenance: List[str] = Field(default_factory=list)


# ---------- Module C: Ranked Candidate ----------
class RankedEvidenceCandidate(EvidenceCandidate):
    raw_combined_score: float
    duration_penalty: float
    diversity_bonus: float = 0.0
    uncertainty: float
    final_rank_score: float
    passes_duration_cap: bool = True


# ---------- Modules D & E: Analyzed Evidence Item ----------
class AnalyzedEvidenceItem(BaseModel):
    evidence_id: str
    candidate_id: str
    category: EvidenceCategory
    start_seconds: float
    end_seconds: float
    duration_fraction: float
    confidence: float
    visual_similarity: float
    motion_consistency: float
    uncertainty: float
    relevant_objects: List[str] = Field(default_factory=list)
    supporting_observations: List[str] = Field(default_factory=list)
    conflicting_observations_matched: List[str] = Field(default_factory=list)
    model_provenance: List[str] = Field(default_factory=list)
    requires_human_verification: bool = True
    rationale: str = ""


# ---------- Modules F & G: Budget, Acquisition Step & Stopping ----------
class HDEAPBudgetConfig(BaseModel):
    """Operational default budgets (explicitly rule-based, not learned optimal values)."""

    max_windows: int = Field(default=5, ge=1, le=10)
    max_total_duration_fraction: float = Field(default=0.50, ge=0.10, le=0.90)
    max_single_window_fraction: float = Field(default=0.45, ge=0.10, le=0.75)
    min_single_window_fraction: float = Field(default=0.05, ge=0.01, le=0.50)
    nms_iou_threshold: float = Field(default=0.30, ge=0.05, le=0.80)
    duration_target_fraction: float = Field(default=0.25, ge=0.05, le=0.50)
    duration_penalty_weight: float = Field(default=0.35, ge=0.0, le=2.0)
    min_informative_score: float = Field(default=0.18, ge=0.0, le=1.0)
    max_uncertainty_threshold: float = Field(default=0.82, ge=0.1, le=1.0)
    policy_type: str = "rule_based_acquisition_policy_v1"


class AcquisitionStep(BaseModel):
    step_index: int
    missing_information: List[str] = Field(default_factory=list)
    selected_evidence_id: Optional[str] = None
    selected_interval_seconds: Optional[Tuple[float, float]] = None
    selected_category: Optional[EvidenceCategory] = None
    information_gain_reason: str = ""
    cumulative_duration_fraction: float = 0.0
    remaining_duration_budget: float = 0.0
    stop_decision: StoppingReason = StoppingReason.CONTINUE


# ---------- Module H: Final Hypothesis Verdict ----------
class HDEAPVerdict(BaseModel):
    hdeap_version: str = "HDEAP_V2_PHASE2"
    video_id: str
    video_duration_seconds: float
    hypothesis: str
    structured_hypothesis: StructuredHypothesis
    status: HypothesisStatus
    confidence: float
    uncertainty_explanation: str
    supporting_evidence: List[AnalyzedEvidenceItem] = Field(default_factory=list)
    potential_counter_evidence: List[AnalyzedEvidenceItem] = Field(default_factory=list)
    verified_contradictions: List[AnalyzedEvidenceItem] = Field(default_factory=list)
    irrelevant_or_insufficient_count: int = 0
    relevant_timestamps: List[Tuple[float, float]] = Field(default_factory=list)
    investigation_history: List[AcquisitionStep] = Field(default_factory=list)
    stopping_reason: StoppingReason
    policy_type: str = "rule_based_acquisition_policy_v1"
    budget_used: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    scope_limit: str = (
        "Phase 2 rule-based sequential acquisition over frozen pretrained encoders + V10/V8 heads. "
        "No learned RL policy or trained contradiction verifier; verified contradictions require human annotation."
    )
    vram_summary: Dict[str, Any] = Field(default_factory=dict)
