"""Strict Pydantic v2 schemas for Feature 13 — Evidence-RAG."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EvidenceChunk(BaseModel):
    chunk_id: str
    video_id: str
    tenant_id: str = "default_tenant"
    feature_id: str
    event_id: Optional[str] = None
    object_id: Optional[str] = None
    track_id: Optional[str] = None
    start_timestamp: Optional[float] = None
    end_timestamp: Optional[float] = None
    description: str
    caption: Optional[str] = None
    relationship_type: Optional[str] = None
    evidence_category: str = "MODEL_PROPOSAL"  # MODEL_PROPOSAL | OBJECT_TRACK | GRAPH_RELATION | HDEAP_CANDIDATE | FORENSIC_ATTRIBUTION
    source_reference: str
    raw_score: Optional[float] = None
    calibration_status: str = "UNCALIBRATED"
    verification_status: str = "UNVERIFIED"
    model_provenance: str
    is_forensic: bool = False


class RetrievedEvidence(BaseModel):
    chunk: EvidenceChunk
    vector_score: float
    keyword_score: float
    combined_score: float


class RAGIndexRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    analysis_payload: Optional[Dict[str, Any]] = None
    reindex: bool = False


class RAGIndexResult(BaseModel):
    video_id: str
    tenant_id: str
    status: str  # READY | SKIPPED_INCOMPLETE | EMPTY
    chunks_indexed: int
    duplicates_skipped: int
    features_indexed: List[str]
    indexed_at: str


class RAGSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    video_id: Optional[str] = None
    feature_id: Optional[str] = None
    event_id: Optional[str] = None
    object_id: Optional[str] = None
    start_after: Optional[float] = None
    end_before: Optional[float] = None
    include_forensics: bool = False
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.10, ge=-1.0, le=1.0)


class RAGAskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    video_id: str = Field(..., min_length=1)
    mode: str = Field(default="evidence_rag")  # standard | evidence_rag
    language: str = Field(default="en")  # en | bn
    top_k: int = Field(default=5, ge=1, le=12)
    include_forensics: bool = False
    use_live_llm: bool = False


class GroundingCheck(BaseModel):
    passed: bool
    fallback_used: bool = False
    violations: List[str] = Field(default_factory=list)
    cited_chunk_ids: List[str] = Field(default_factory=list)
    cited_timestamps: List[List[float]] = Field(default_factory=list)


class RAGAskResponse(BaseModel):
    mode: str
    video_id: str
    language: str
    direct_answer: str
    detailed_explanation: str
    supporting_evidence: List[RetrievedEvidence]
    relevant_timestamps: List[Dict[str, Any]]
    source_features: List[str]
    uncertainty: str
    limitations: List[str]
    grounding: GroundingCheck
    generator_backend: str
    bilingual_retrieval_note: Optional[str] = None
    pipeline_stages: List[Dict[str, Any]] = Field(default_factory=list)
