/**
 * SceneMindX Phase 7 — Strict TypeScript Contracts matching PreWebHardenedAPI
 * and UnifiedSceneMindOrchestrator outputs. No fabricated fields or fake metrics.
 */

export type NavSectionId =
  | 'dashboard'
  | 'library'
  | 'upload'
  | 'f01_timeline'
  | 'f02_multi_event'
  | 'f03_sequence'
  | 'f04_f05_tracking'
  | 'f06_event_object'
  | 'f07_chain_qa'
  | 'f08_replay'
  | 'f09_graph'
  | 'f10_hdeap'
  | 'f11_mars'
  | 'f13_evidence_rag'
  | 'evidence_review'
  | 'f12_chatbot'
  | 'reports'
  | 'settings';

export type VerificationStatus =
  | 'PREANNOTATED_UNVERIFIED'
  | 'HUMAN_VERIFIED'
  | 'REJECTED'
  | 'NEEDS_ADJUDICATION';

export type HDEAPVerdict =
  | 'SUPPORTED_CANDIDATE_EVIDENCE'
  | 'CONTESTED'
  | 'INSUFFICIENT_EVIDENCE';

export interface UploadedVideoRecord {
  video_ref: string;
  video_id: string | null;
  filename: string;
  size_bytes: number;
  extension: string;
  tenant_id: string;
  uploaded_at: string;
  analyzed: boolean;
  duration_seconds: number | null;
}

export interface TimelineEvent {
  event_id?: string;
  start_sec?: number;
  end_sec?: number;
  start_time?: number;
  end_time?: number;
  score?: number;
  confidence?: number;
  caption?: string;
  action_label?: string;
  dominant_action?: string;
  provenance?: string;
  label?: string;
  observed_objects?: string[];
  tracked_object_ids?: string[];
  blip_frame_captions?: string[];
  blip_max_confidence?: number;
  diagnostic_state?: string;
  action_interpretation?: {
    displayed_action?: string;
    action_gate_passed?: boolean;
    raw_kinetics400_top1?: string | null;
    raw_kinetics400_confidence?: number;
    confidence_threshold?: number;
  };
  [key: string]: unknown;
}

export interface PersonCountingMetrics {
  personDetectionsTotal: number;
  activePersonTracksNow: number;
  uniquePersonTrackIds: number;
  personTrackIdList: string[];
  maxSimultaneousPersonTracks: number;
  trackFragmentationCount: number;
  quarantinedDetectionsCount: number;
  quarantinedDetections: Array<Record<string, any>>;
  unconfirmedSingleFrameTracks: Array<Record<string, any>>;
  potentialDuplicateTracks: Array<Record<string, any>>;
  nativeResolution: [number, number] | null;
}

export interface TrackObservation {
  frame_index?: number;
  timestamp?: number;
  bbox_xyxy?: [number, number, number, number];
  confidence?: number;
  class_name?: string;
}

export interface ObjectTrack {
  track_id: string | number;
  class_name?: string;
  super_category?: string;
  start_sec?: number;
  end_sec?: number;
  first_timestamp?: number;
  last_timestamp?: number;
  mean_confidence?: number;
  status?: string;
  observations?: TrackObservation[];
  occlusion_gaps?: number;
  [key: string]: unknown;
}

export interface GraphNodeData {
  id: string;
  node_type?: string;
  label?: string;
  start_sec?: number;
  end_sec?: number;
  metadata?: Record<string, unknown>;
}

export interface GraphEdgeData {
  source: string;
  target: string;
  relation: string;
  confidence?: number;
  is_verified?: boolean;
  evidence_ref?: string;
}

export interface UnifiedGraphPayload {
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
  summary?: Record<string, unknown>;
}

export interface EvidenceItem {
  evidence_id?: string;
  source_feature?: string;
  video_id?: string;
  start_sec?: number;
  end_sec?: number;
  score?: number;
  polarity?: string;
  category?: string;
  description?: string;
  is_verified?: boolean;
  [key: string]: unknown;
}

export interface ProvenanceRecord {
  video_id: string;
  feature_id: string;
  model_version: string;
  timestamp: string;
  evidence_reference: string;
  model_confidence: number | null;
  uncertainty: number;
  provenance: string;
}

export interface ChatbotResponsePayload {
  reply: string;
  language?: string;
  used_live_llm?: boolean;
  citations?: string[];
  citation_audit?: Record<string, unknown>;
  routed_features?: string[];
  [key: string]: unknown;
}

export interface ManipulationOutput {
  video_id?: string;
  fake_prob?: number;
  video_score?: number;
  logits?: number[];
  frame_contrib?: number[];
  patch_contrib?: number[][][] | number[][];
  suspicious_intervals?: Array<{
    start_sec: number;
    end_sec: number;
    peak_score?: number;
    z_score?: number;
  }>;
  attribution_disclaimer?: string;
  is_calibrated?: boolean;
  [key: string]: unknown;
}

export interface OrchestratorResult {
  phase: string;
  video_id: string;
  video_duration_seconds: number;
  execution_plan: {
    selected_features: string[];
    detected_language?: string;
    request_mode?: string;
    steps?: Array<{ feature_id: string; reason?: string }>;
  };
  feature_outputs: Record<string, any>;
  cross_feature_reasoning: {
    unified_graph?: UnifiedGraphPayload;
    evidence_fusion?: {
      fusion_status?: string;
      total_input_items?: number;
      deduplicated_count?: number;
      supporting_count?: number;
      potential_counter_count?: number;
      verified_contradictions_count?: number;
      fused_evidence?: EvidenceItem[];
      [key: string]: unknown;
    };
    confidence_assessment?: {
      is_statistically_calibrated?: boolean;
      overall_reliability_band?: string;
      model_confidences?: Array<{
        feature_id: string;
        raw_confidence: number | null;
        calibration_status?: string;
      }>;
    };
    [key: string]: unknown;
  };
  chatbot_response: ChatbotResponsePayload | null;
  gpu_telemetry: Record<string, unknown>;
  perception_diagnostics?: Record<string, any>;
}

export interface HardenedExecutionEnvelope {
  status: string;
  tenant_id: string;
  injection_detected?: boolean;
  injection_flags?: string[];
  graph_audit?: Record<string, unknown>;
  chatbot_timestamp_audit?: Record<string, unknown> | null;
  provenance_records?: ProvenanceRecord[];
  orchestrator_result?: OrchestratorResult;
  message?: string;
  error_type?: string;
}

export interface SystemHealthResponse {
  status_code: number;
  api_version: string;
  readiness_verdict: string;
  production_ready: boolean;
  model_registry_ok: boolean;
  cors_config: Record<string, unknown>;
  timeout_seconds: number;
  gpu_telemetry: Record<string, any>;
  endpoints: Array<{ method: string; path: string; handler: string }>;
}

export interface FeatureModelSpec {
  feature_id: string;
  feature_name: string;
  version: string;
  model_name: string;
  training_status?: string;
  calibration_status?: string;
  known_limitations?: string;
  [key: string]: unknown;
}

export interface ResearchAnnotationItem {
  record_id: string;
  source_video_id: string;
  annotation_type: string;
  feature_targets: string[];
  verification_status: VerificationStatus;
  annotator_id: string;
  start_sec?: number;
  end_sec?: number;
  bbox_xyxy?: number[];
  caption?: string;
  label?: string;
  confidence?: number;
  [key: string]: unknown;
}

export interface ResearchAnnotationQueueResponse {
  status_code: number;
  read_only: boolean;
  cli_instruction: string;
  total_items: number;
  status_counts: Record<VerificationStatus, number>;
  items: ResearchAnnotationItem[];
}

export interface ChatTurn {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  language?: string;
  routedFeatures?: string[];
  citations?: string[];
  clipPreview?: { startSec: number; endSec: number; label: string };
  injectionDetected?: boolean;
}
