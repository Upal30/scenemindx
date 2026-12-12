"""Strict Pydantic v2 schemas for SceneMindX_Enhanced shared representations and all 12 features."""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field, field_validator


class FeatureStatus(str, Enum):
    OK = "ok"
    UNAVAILABLE = "unavailable"
    INSUFFICIENT_INPUTS = "insufficient_inputs"
    ERROR = "error"


class HypothesisStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    UNVERIFIED = "UNVERIFIED"


class TimeInterval(BaseModel):
    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., ge=0.0)

    @field_validator("end_seconds")
    @classmethod
    def check_order(cls, v: float, info) -> float:
        start = info.data.get("start_seconds", 0.0)
        if v < start:
            raise ValueError(f"end_seconds ({v}) must be >= start_seconds ({start})")
        return v


class BaseFeatureOutput(BaseModel):
    feature_id: str
    feature_name: str
    model_version: str
    status: FeatureStatus = FeatureStatus.OK
    available_models: Dict[str, bool] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    scope_limit: str = ""
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------- Shared Video Representation Schemas ----------
class VideoMetadata(BaseModel):
    video_id: str
    path: str
    fps: float
    frame_count: int
    duration_seconds: float
    width: int
    height: int
    decoder_backend: str = "opencv"


class ObjectDetection(BaseModel):
    detection_id: str
    frame_index: int
    timestamp_seconds: float
    label: str
    score: float
    bbox_xywh_norm: Tuple[float, float, float, float]
    bbox_xyxy_px: Tuple[float, float, float, float]
    has_clip_embedding: bool = False
    has_osnet_embedding: bool = False


class TrackObservation(BaseModel):
    frame_index: int
    timestamp_seconds: float
    bbox_xywh_norm: Tuple[float, float, float, float]
    score: float
    detection_id: str


class ObjectTrack(BaseModel):
    track_id: str
    label: str
    is_person: bool
    start_seconds: float
    end_seconds: float
    observations: List[TrackObservation] = Field(default_factory=list)
    identity_disclaimer: str = (
        "Heuristic online tracklet from SSDLite320 + CLIP/OSNet; long-term identity is not validated."
    )


# ---------- Feature 01: Automatic Event Timeline ----------
class EventSegment(BaseModel):
    event_id: str
    start_seconds: float
    end_seconds: float
    norm_start: float
    norm_end: float
    confidence: float
    label: Optional[str] = None
    caption: Optional[str] = None
    context_tags: List[str] = Field(default_factory=list)
    caption_source: str = "none"


class Feature01Input(BaseModel):
    top_k: int = Field(default=5, ge=1, le=50)
    nms_iou: float = Field(default=0.6, ge=0.05, le=1.0)


class Feature01Output(BaseFeatureOutput):
    events: List[EventSegment] = Field(default_factory=list)
    duration_seconds: float = 0.0
    threshold: Optional[float] = None


# ---------- Feature 02: Multi-Event Reasoning ----------
class EventRelation(BaseModel):
    event_a_id: str
    event_b_id: str
    predicted_relation: str
    scores: Dict[str, float]
    timestamp_relation: Optional[str] = None


class Feature02Input(BaseModel):
    event_windows: Optional[List[Tuple[float, float]]] = None
    captions: Optional[List[str]] = None
    events: Optional[List[EventSegment]] = None
    max_pairs: int = Field(default=10, ge=1, le=100)


class Feature02Output(BaseFeatureOutput):
    relations: List[EventRelation] = Field(default_factory=list)


# ---------- Feature 03: Event Sequence Analysis ----------
class SequenceCheck(BaseModel):
    event_ids: List[str]
    predicted_class: str
    scores: Dict[str, float]
    is_chronological_by_model: bool


class Feature03Input(BaseModel):
    event_windows: Optional[List[Tuple[float, float]]] = None
    captions: Optional[List[str]] = None
    events: Optional[List[EventSegment]] = None


class Feature03Output(BaseFeatureOutput):
    sequence_checks: List[SequenceCheck] = Field(default_factory=list)
    overall_consistency_score: Optional[float] = None


# ---------- Feature 04: Temporal Relationship Graph ----------
class GraphNode(BaseModel):
    node_id: str
    node_type: str  # "event" | "object"
    label: str
    start_seconds: float
    end_seconds: float
    confidence: Optional[float] = None
    attributes: Dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    edge_id: str
    source_id: str
    target_id: str
    edge_type: str  # "temporal_event" | "track_continuity" | "event_object"
    relation: str
    confidence: float
    verified_by: str
    attributes: Dict[str, Any] = Field(default_factory=dict)


class Feature04Input(BaseModel):
    events: Optional[List[EventSegment]] = None
    event_relations: Optional[List[EventRelation]] = None
    event_object_links: Optional[List[Dict[str, Any]]] = None
    max_track_edges: int = Field(default=30, ge=1, le=200)


class Feature04Output(BaseFeatureOutput):
    nodes: List[GraphNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)


# ---------- Feature 05: Object-Centric Temporal Memory ----------
class ObjectMemoryEntry(BaseModel):
    object_id: str
    label: str
    is_person: bool
    first_seen_seconds: float
    last_seen_seconds: float
    observation_count: int
    reid_backend: str
    long_gap_association_scores: List[Dict[str, Any]] = Field(default_factory=list)
    history_timestamps: List[float] = Field(default_factory=list)


class Feature05Input(BaseModel):
    query_label: Optional[str] = None
    max_reassoc_checks: int = Field(default=20, ge=1, le=200)


class Feature05Output(BaseFeatureOutput):
    objects: List[ObjectMemoryEntry] = Field(default_factory=list)
    total_detections_indexed: int = 0


# ---------- Feature 06: Event-to-Object Relationship ----------
class EventObjectLink(BaseModel):
    event_id: str
    object_id: str
    detection_id: str
    object_label: str
    event_caption_used: str
    timestamp_seconds: float
    predicted_class: str
    confidence: float
    scores: Dict[str, float]


class Feature06Input(BaseModel):
    events: Optional[List[EventSegment]] = None
    caption_override: Optional[str] = None
    max_links_per_event: int = Field(default=5, ge=1, le=30)


class Feature06Output(BaseFeatureOutput):
    links: List[EventObjectLink] = Field(default_factory=list)


# ---------- Feature 07: Event Chain Analysis (+ VideoQA) ----------
class ChainCandidateScore(BaseModel):
    candidate_index: int
    caption: str
    score: float
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None


class VideoQAResult(BaseModel):
    question: str
    options: List[str]
    answer_index: int
    answer: str
    scores: List[float]


class Feature07Input(BaseModel):
    events: Optional[List[EventSegment]] = None
    context_windows: Optional[List[Tuple[float, float]]] = None
    context_captions: Optional[List[str]] = None
    candidate_windows: Optional[List[Tuple[float, float]]] = None
    candidate_captions: Optional[List[str]] = None
    qa_question: Optional[str] = None
    qa_options: Optional[List[str]] = None


class Feature07Output(BaseFeatureOutput):
    chronological_chain: Dict[str, Any] = Field(default_factory=dict)
    ranked_successors: List[ChainCandidateScore] = Field(default_factory=list)
    videoqa: Optional[VideoQAResult] = None


# ---------- Feature 08: Event Replay ----------
class ReplaySegment(BaseModel):
    rank: int
    start_seconds: float
    end_seconds: float
    confidence: float


class Feature08Input(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    nms_iou: float = Field(default=0.6, ge=0.05, le=1.0)


class Feature08Output(BaseFeatureOutput):
    query: str = ""
    segments: List[ReplaySegment] = Field(default_factory=list)


# ---------- Feature 09: Interactive Event Graph ----------
class EdgeAuditItem(BaseModel):
    edge_id: str
    predicted_class: str
    consistency_score: float
    scores: Dict[str, float]
    check_source: str  # "neural_f09_track_head" | "symbolic_interval_check"


class GraphEditOperation(BaseModel):
    op: str  # "update_node_label" | "delete_edge" | "add_edge" | "verify_edge"
    target_id: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)
    actor: str = "user"


class Feature09Input(BaseModel):
    graph_nodes: List[GraphNode] = Field(default_factory=list)
    graph_edges: List[GraphEdge] = Field(default_factory=list)
    edits: List[GraphEditOperation] = Field(default_factory=list)
    version: int = 1


class Feature09Output(BaseFeatureOutput):
    graph_version: int = 1
    nodes: List[GraphNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)
    edge_audits: List[EdgeAuditItem] = Field(default_factory=list)
    symbolic_issues: List[str] = Field(default_factory=list)
    edit_history: List[Dict[str, Any]] = Field(default_factory=list)


# ---------- Feature 10: HDEAP ----------
class EvidenceItem(BaseModel):
    evidence_id: str
    start_seconds: float
    end_seconds: float
    ranking_score: float
    polarity: str  # "supporting_candidate" | "contradictory_candidate" | "discriminative_candidate"
    source_model: str
    overlapping_event_ids: List[str] = Field(default_factory=list)
    overlapping_object_labels: List[str] = Field(default_factory=list)
    rationale: str = ""


class InvestigationStep(BaseModel):
    step_index: int
    action: str
    detail: str
    timestamps_inspected: List[Tuple[float, float]] = Field(default_factory=list)


class Feature10Input(BaseModel):
    hypothesis: str = Field(..., min_length=1)
    question: Optional[str] = None
    competing_hypothesis: Optional[str] = None
    top_k: int = Field(default=3, ge=1, le=10)
    expected_objects: List[str] = Field(default_factory=list)


class Feature10Output(BaseFeatureOutput):
    hypothesis: str = ""
    question: str = ""
    competing_hypothesis: Optional[str] = None
    hypothesis_status: HypothesisStatus = HypothesisStatus.UNVERIFIED
    supporting_evidence: List[EvidenceItem] = Field(default_factory=list)
    contradictory_evidence: List[EvidenceItem] = Field(default_factory=list)
    discriminative_evidence: List[EvidenceItem] = Field(default_factory=list)
    evidence_history: List[InvestigationStep] = Field(default_factory=list)
    video_fraction_retrieved: float = 0.0
    status_rationale: str = ""


# ---------- Feature 11: Partial AI Manipulation Detection (MARS) ----------
class PatchHotspot(BaseModel):
    frame_timestamp_seconds: float
    peak_patch_row: int
    peak_patch_col: int
    grid_size: int = 24
    peak_patch_value: float
    mean_positive_patch_value: float
    bbox_norm_xyxy: Tuple[float, float, float, float]


class SuspiciousInterval(BaseModel):
    start_seconds: float
    end_seconds: float
    peak_global_z: float
    peak_frame_contribution: float
    max_clip_fake_prob: float
    frames_flagged: int
    top_spatial_hotspot: Optional[PatchHotspot] = None


class FrameAttribution(BaseModel):
    timestamp_seconds: float
    frame_contribution: float
    global_z_score: float
    clip_fake_prob: float
    peak_patch_value: float
    peak_patch_row: int
    peak_patch_col: int


class Feature11Input(BaseModel):
    clip_stride_frames: Optional[int] = None  # defaults to overlapping 32 sampled frames
    z_threshold: float = Field(default=2.0, ge=0.5, le=10.0)
    include_full_patch_maps: bool = False


class Feature11Output(BaseFeatureOutput):
    video_name: str = ""
    max_clip_fake_prob: float = 0.0
    top2_mean_clip_fake_prob: float = 0.0
    mean_clip_fake_prob: float = 0.0
    real_reference_percentile: Optional[float] = None
    fake_reference_percentile: Optional[float] = None
    gate_summary: Optional[List[float]] = None
    suspicious_intervals: List[SuspiciousInterval] = Field(default_factory=list)
    top_evidence_frames: List[FrameAttribution] = Field(default_factory=list)
    top_spatial_hotspots: List[PatchHotspot] = Field(default_factory=list)
    patch_grid_shape: Optional[Tuple[int, int]] = None
    patch_maps_retained_count: int = 0
    full_patch_maps: Optional[List[Dict[str, Any]]] = None


# ---------- Feature 12: Intelligent Chatbot + Tool Routing ----------
class ToolRouteDecision(BaseModel):
    intent: str
    routed_features: List[str]
    extracted_params: Dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class CitationCheckResult(BaseModel):
    passed: bool
    cited_timestamps_found: List[float] = Field(default_factory=list)
    unverified_timestamps: List[float] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class Feature12Input(BaseModel):
    question: str = Field(..., min_length=1)
    analysis_payload: Optional[Dict[str, Any]] = None
    history: List[Dict[str, str]] = Field(default_factory=list)
    max_new_tokens: int = Field(default=320, ge=16, le=1024)
    auto_route_tools: bool = True


class Feature12Output(BaseFeatureOutput):
    question: str = ""
    reply: str = ""
    routing: Optional[ToolRouteDecision] = None
    citation_check: Optional[CitationCheckResult] = None
    used_payload_keys: List[str] = Field(default_factory=list)


# ---------- Canonical Unified State ----------
class SceneMindXAnalysisState(BaseModel):
    video: VideoMetadata
    feature_01: Optional[Feature01Output] = None
    feature_02: Optional[Feature02Output] = None
    feature_03: Optional[Feature03Output] = None
    feature_04: Optional[Feature04Output] = None
    feature_05: Optional[Feature05Output] = None
    feature_06: Optional[Feature06Output] = None
    feature_07: Optional[Feature07Output] = None
    feature_08_history: List[Feature08Output] = Field(default_factory=list)
    feature_09: Optional[Feature09Output] = None
    feature_10_history: List[Feature10Output] = Field(default_factory=list)
    feature_11: Optional[Feature11Output] = None

    def to_compact_chat_payload(self, focus_features: Optional[List[str]] = None) -> Dict[str, Any]:
        """Compact, grounded summary payload for Feature 12 context window.

        When focus_features (e.g. ['11']) is supplied by the tool router, only
        video metadata and the routed feature outputs are included so the 1.7B
        model stays tightly focused on the relevant evidence.
        """
        want = set(focus_features) if focus_features else None
        def _include(fid: str) -> bool:
            return want is None or fid in want

        payload: Dict[str, Any] = {
            "video": {
                "video_id": self.video.video_id,
                "duration_seconds": round(self.video.duration_seconds, 2),
                "fps": round(self.video.fps, 2),
                "resolution": f"{self.video.width}x{self.video.height}",
            }
        }
        if self.feature_01 and _include("01"):
            payload["feature_01_timeline"] = {
                "status": self.feature_01.status.value,
                "scope_limit": self.feature_01.scope_limit,
                "events": [
                    {
                        "event_id": e.event_id,
                        "start_seconds": round(e.start_seconds, 2),
                        "end_seconds": round(e.end_seconds, 2),
                        "confidence": round(e.confidence, 4),
                        "context_tags": e.context_tags[:5],
                        "caption": e.caption,
                    }
                    for e in self.feature_01.events[:8]
                ],
            }
        if self.feature_02 and _include("02"):
            payload["feature_02_multi_event"] = {
                "status": self.feature_02.status.value,
                "relations": [r.model_dump() for r in self.feature_02.relations[:8]],
            }
        if self.feature_03 and _include("03"):
            payload["feature_03_sequence"] = {
                "status": self.feature_03.status.value,
                "overall_consistency_score": self.feature_03.overall_consistency_score,
                "checks": [c.model_dump() for c in self.feature_03.sequence_checks[:5]],
            }
        if self.feature_05 and _include("05"):
            payload["feature_05_objects"] = {
                "status": self.feature_05.status.value,
                "total_detections": self.feature_05.total_detections_indexed,
                "objects": [
                    {
                        "object_id": o.object_id,
                        "label": o.label,
                        "first_seen_seconds": round(o.first_seen_seconds, 2),
                        "last_seen_seconds": round(o.last_seen_seconds, 2),
                        "observations": o.observation_count,
                    }
                    for o in self.feature_05.objects[:10]
                ],
            }
        if self.feature_06 and _include("06"):
            payload["feature_06_event_object_links"] = {
                "status": self.feature_06.status.value,
                "scope_limit": self.feature_06.scope_limit,
                "links": [
                    {
                        "event_id": l.event_id,
                        "object_id": l.object_id,
                        "object_label": l.object_label,
                        "timestamp_seconds": round(l.timestamp_seconds, 2),
                        "predicted_class": l.predicted_class,
                        "confidence": round(l.confidence, 4),
                    }
                    for l in self.feature_06.links[:10]
                ],
            }
        if self.feature_07 and _include("07"):
            payload["feature_07_chain"] = {
                "status": self.feature_07.status.value,
                "scope_limit": self.feature_07.scope_limit,
                "chronological_chain": self.feature_07.chronological_chain,
                "ranked_successors": [c.model_dump() for c in self.feature_07.ranked_successors[:5]],
                "videoqa": self.feature_07.videoqa.model_dump() if self.feature_07.videoqa else None,
            }
        if self.feature_08_history and _include("08"):
            latest = self.feature_08_history[-1]
            payload["feature_08_replay"] = {
                "query": latest.query,
                "segments": [s.model_dump() for s in latest.segments[:5]],
            }
        if self.feature_09 and _include("09"):
            payload["feature_09_graph"] = {
                "graph_version": self.feature_09.graph_version,
                "node_count": len(self.feature_09.nodes),
                "edge_count": len(self.feature_09.edges),
                "symbolic_issues": self.feature_09.symbolic_issues[:5],
                "audits": [a.model_dump() for a in self.feature_09.edge_audits[:8]],
            }
        if self.feature_10_history and _include("10"):
            latest = self.feature_10_history[-1]
            payload["feature_10_hdeap"] = {
                "hypothesis": latest.hypothesis,
                "hypothesis_status": latest.hypothesis_status.value,
                "status_rationale": latest.status_rationale,
                "video_fraction_retrieved": round(latest.video_fraction_retrieved, 3),
                "supporting_evidence": [
                    {
                        "start_seconds": round(e.start_seconds, 2),
                        "end_seconds": round(e.end_seconds, 2),
                        "ranking_score": round(e.ranking_score, 4),
                        "overlapping_object_labels": e.overlapping_object_labels,
                    }
                    for e in latest.supporting_evidence[:3]
                ],
                "contradictory_evidence": [
                    {
                        "start_seconds": round(e.start_seconds, 2),
                        "end_seconds": round(e.end_seconds, 2),
                        "rationale": e.rationale,
                    }
                    for e in latest.contradictory_evidence[:3]
                ],
            }
        if self.feature_11 and _include("11"):
            payload["feature_11_manipulation"] = {
                "status": self.feature_11.status.value,
                "max_clip_fake_prob": round(self.feature_11.max_clip_fake_prob, 4),
                "top2_mean_clip_fake_prob": round(self.feature_11.top2_mean_clip_fake_prob, 4),
                "mean_clip_fake_prob": round(self.feature_11.mean_clip_fake_prob, 4),
                "real_reference_percentile": self.feature_11.real_reference_percentile,
                "suspicious_intervals": [
                    {
                        "start_seconds": round(s.start_seconds, 2),
                        "end_seconds": round(s.end_seconds, 2),
                        "peak_global_z": round(s.peak_global_z, 3),
                        "max_clip_fake_prob": round(s.max_clip_fake_prob, 4),
                        "top_spatial_hotspot": s.top_spatial_hotspot.model_dump()
                        if s.top_spatial_hotspot
                        else None,
                    }
                    for s in self.feature_11.suspicious_intervals[:5]
                ],
                "warnings": self.feature_11.warnings,
            }
        return payload
