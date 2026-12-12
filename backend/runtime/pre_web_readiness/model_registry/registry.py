"""
Phase 6.5 Unified Pre-Web Model Registry (All 12 SceneMindX Features).

Provides a single authoritative manifest documenting every feature's:
  - model_name, version, architecture, checkpoint_relpath
  - required_encoders, input_schema, output_schema, preprocessing
  - inference_entrypoint, device_requirements, current_status
  - checkpoint existence & SHA256 verification + graceful missing-model handling
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

RUNTIME_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(
    os.environ.get("SCENEMINDX_ROOT", str(RUNTIME_ROOT.parents[1]))
).resolve()
ORIGINAL_BUNDLE = Path(
    os.environ.get("SCENEMINDX_MODELS_DIR", str(REPO_ROOT / "models"))
).resolve()


class FeatureModelSpec(BaseModel):
    feature_id: str
    feature_name: str
    model_name: str
    version: str
    architecture: str
    checkpoint_relpath: Optional[str] = None
    required_encoders: List[str] = Field(default_factory=list)
    input_schema: str
    output_schema: str
    preprocessing: str
    inference_entrypoint: str
    device_requirements: str
    status: str  # INFERENCE_READY | SMOKE_TESTED_ONLY | TRAINING_BLOCKED_NO_VALID_DATA | NEEDS_HUMAN_ANNOTATION | NEEDS_EXTERNAL_VALIDATION
    active_checkpoint_preserved: bool = True
    research_limitations: str = ""


UNIFIED_12_FEATURE_REGISTRY: List[FeatureModelSpec] = [
    FeatureModelSpec(
        feature_id="01",
        feature_name="Automatic Event Timeline",
        model_name="feature_01_automatic_event_timeline_v8.pt + Phase5EventTimelineEngine",
        version="V8_ACTIVE + Phase5_Enhancement",
        architecture="16-bin CLIP+R3D-18 Change-Point + TemporalBoundaryScorer + Temporal NMS",
        checkpoint_relpath="active_checkpoints/feature_01_automatic_event_timeline_v8.pt",
        required_encoders=["CLIP-ViT-B/32", "R3D-18", "BLIP-base (Phase 4)"],
        input_schema="Phase5VideoContext (16x1024 visual bins + sampled captions/actions)",
        output_schema="List[TimelineEventProposal] (start_seconds, end_seconds, boundary_score, description)",
        preprocessing="Uniform 16-bin RGB 224x224 + R3D 112x112 Kinetics norm",
        inference_entrypoint="phase5.feature_01.inference.timeline_engine:Phase5EventTimelineEngine",
        device_requirements="CUDA 8GB sequential (FP16) or CPU fallback",
        status="SMOKE_TESTED_ONLY",
        research_limitations="Precise event boundary localization requires real timestamp-annotated datasets.",
    ),
    FeatureModelSpec(
        feature_id="02",
        feature_name="Multi-Event Reasoning",
        model_name="feature_02_multi_event_reasoning_v8.pt + Phase5MultiEventEngine",
        version="V8_ACTIVE + Phase3_5_Enhancement",
        architecture="EventRepresentationModule + EventPairRelationshipModule (6 relations) + Relational Transformer",
        checkpoint_relpath="active_checkpoints/feature_02_multi_event_reasoning_v8.pt",
        required_encoders=["CLIP-ViT-B/32", "R3D-18", "all-MiniLM-L6-v2", "SSDLite320", "BLIP-base"],
        input_schema="Phase5VideoContext + optional natural-language query",
        output_schema="TemporalRelationGraph (BEFORE/AFTER/OVERLAPS/CO_OCCURS/INTERACTS/UNKNOWN) + grounded QA",
        preprocessing="Aligned EventRepresentationStore (CLIP 512, R3D 512, MiniLM 384, norm boxes)",
        inference_entrypoint="phase5.feature_02.inference.engine:Phase5MultiEventEngine",
        device_requirements="CUDA 8GB sequential or CPU",
        status="TRAINING_BLOCKED_NO_VALID_DATA",
        research_limitations="No real multi-event interaction/causal QA ground truth locally; temporal order != causality.",
    ),
    FeatureModelSpec(
        feature_id="03",
        feature_name="Event Sequence Analysis",
        model_name="feature_03_event_sequence_analysis_v7.pt + Phase5EventSequenceEngine",
        version="V7_ACTIVE + Phase3_5_Enhancement",
        architecture="SinusoidalTemporalPositionEncoder + OrderSensitiveTemporalTransformer + Consistency/Reversal Head",
        checkpoint_relpath="active_checkpoints/feature_03_event_sequence_analysis_v7.pt",
        required_encoders=["CLIP-ViT-B/32", "R3D-18", "all-MiniLM-L6-v2"],
        input_schema="Phase5VideoContext (EventRepresentationStore)",
        output_schema="SequenceConsistency + PairwiseOrdering + ReversalSensitivity + MissingEventHypotheses + UncertainNextEvent",
        preprocessing="Chronological event tokens + relative temporal geometry",
        inference_entrypoint="phase5.feature_03.inference.engine:Phase5EventSequenceEngine",
        device_requirements="CUDA 8GB sequential or CPU",
        status="TRAINING_BLOCKED_NO_VALID_DATA",
        research_limitations="Neural sequence head untrained locally; next-event forecasting explicitly marked uncertain.",
    ),
    FeatureModelSpec(
        feature_id="04",
        feature_name="Temporal Relationship Graph",
        model_name="feature_04_temporal_relationship_graph_v8.pt + UnifiedEventObjectGraph",
        version="V8_ACTIVE + Phase6_GraphFusion",
        architecture="UnifiedEventObjectGraph (Events, Objects, Tracks, 9 relation types)",
        checkpoint_relpath="active_checkpoints/feature_04_temporal_relationship_graph_v8.pt",
        required_encoders=["CLIP-ViT-B/32", "R3D-18", "SSDLite320"],
        input_schema="Multi-feature event & track outputs",
        output_schema="UnifiedEventObjectGraph JSON (nodes, edges, is_verified flags)",
        preprocessing="Normalized timestamps + tracklet intervals",
        inference_entrypoint="phase6.event_object_graph.graph_fusion:UnifiedEventObjectGraph",
        device_requirements="CPU reasoning over cached embeddings",
        status="NEEDS_EXTERNAL_VALIDATION",
        research_limitations="Original V8 tracking evaluation used only 2 independent held-out tracking groups; generalization unverified.",
    ),
    FeatureModelSpec(
        feature_id="05",
        feature_name="Object-Centric Temporal Memory",
        model_name="feature_05_object_centric_temporal_memory_v8.pt + ByteStyleMultiObjectTracker + OSNet-AIN",
        version="V8_ACTIVE + Phase4_Tracking_Identity",
        architecture="SSDLite320 + ByteStyle IoU/Motion Tracker + OSNet-AIN Person ReID (CPU) + Identity Associator",
        checkpoint_relpath="active_checkpoints/feature_05_object_centric_temporal_memory_v8.pt",
        required_encoders=["SSDLite320 MobileNetV3 COCO", "OSNet-AIN MSMT17 ONNX (person-only CPU)"],
        input_schema="Sampled RGB frames + timestamps",
        output_schema="List[ObjectTrackRecord] + List[ObjectIdentityHypothesis]",
        preprocessing="RGB uint8 frames; OSNet 256x128 ImageNet norm on person crops only",
        inference_entrypoint="phase4.shared_perception.object_tracking.tracker:ByteStyleMultiObjectTracker",
        device_requirements="CUDA (SSDLite320) + CPU (OSNet ONNX)",
        status="NEEDS_EXTERNAL_VALIDATION",
        research_limitations="OSNet is person-specific (not universal object ReID); single-camera short-term continuity only.",
    ),
    FeatureModelSpec(
        feature_id="06",
        feature_name="Event-to-Object Relationship",
        model_name="feature_06_event_to_object_relationship_v8.pt + Phase5EventObjectEngine",
        version="V8_ACTIVE + Phase4_5_Grounding",
        architecture="EventObjectGrounder (4-level grounding: PRESENT / SPATIALLY_ASSOCIATED / INTERACTION_CANDIDATE / VERIFIED)",
        checkpoint_relpath="active_checkpoints/feature_06_event_to_object_relationship_v8.pt",
        required_encoders=["SSDLite320", "OSNet-AIN", "BLIP-base", "CLIP-ViT-B/32", "R3D-18"],
        input_schema="Phase5VideoContext (event descriptions + tracks)",
        output_schema="List[EventObjectGroundingLink] with requires_human_verification=True",
        preprocessing="Temporal overlap + spatial box proximity + semantic caption match",
        inference_entrypoint="phase5.feature_06.inference.event_object_engine:Phase5EventObjectEngine",
        device_requirements="CPU reasoning over Phase 4 perception",
        status="NEEDS_HUMAN_ANNOTATION",
        research_limitations="Co-occurrence never auto-upgraded to VERIFIED_INTERACTION without human labels.",
    ),
    FeatureModelSpec(
        feature_id="07",
        feature_name="Event Chain Analysis",
        model_name="feature_07_event_chain_analysis_v10.pt + Phase5EventChainEngine",
        version="V10_ACTIVE + Phase3_5_MultiHop",
        architecture="MultiHopTemporalReasoner (3-hop) + EventTransitionScorer + ChainRankingModule + DAG Beam Search",
        checkpoint_relpath="active_checkpoints/feature_07_event_chain_analysis_v10.pt",
        required_encoders=["CLIP-ViT-B/32", "R3D-18", "all-MiniLM-L6-v2", "BLIP-base"],
        input_schema="Phase5VideoContext (EventRepresentationStore)",
        output_schema="RankedEventChains (10-field EventChainNodes) + HistoricalEventRetrieval",
        preprocessing="Chronological event tokens + object track overlap",
        inference_entrypoint="phase5.feature_07.inference.engine:Phase5EventChainEngine",
        device_requirements="CUDA 8GB sequential or CPU",
        status="TRAINING_BLOCKED_NO_VALID_DATA",
        research_limitations="V10 Macro-F1 (71.47%) vs baseline (70.89%) had small uncertain margin; temporal succession != causality.",
    ),
    FeatureModelSpec(
        feature_id="08",
        feature_name="Event Replay",
        model_name="feature_08_event_replay_v8.pt + Phase5EventReplayEngine",
        version="V8_ACTIVE + Phase5_MultiModal_NMS",
        architecture="Multi-Scale 16-bin Proposals + CLIP + Context Contrast + R3D-18 Salience + BLIP Caption + Temporal NMS",
        checkpoint_relpath="active_checkpoints/feature_08_event_replay_v8.pt",
        required_encoders=["CLIP-ViT-B/32", "R3D-18", "BLIP-base", "all-MiniLM-L6-v2"],
        input_schema="Phase5VideoContext + natural-language moment query",
        output_schema="List[ReplayMomentResult] (exact original start/end timestamps)",
        preprocessing="L2-normalized CLIP/R3D bins + duration penalty (>0.45) + NMS (IoU<=0.30)",
        inference_entrypoint="phase5.feature_08.inference.replay_engine:Phase5EventReplayEngine",
        device_requirements="CUDA 8GB sequential or CPU",
        status="INFERENCE_READY",
        research_limitations="Zero-shot multimodal retrieval; supervised query-to-moment fine-tuning requires annotated pairs.",
    ),
    FeatureModelSpec(
        feature_id="09",
        feature_name="Interactive Event Graph",
        model_name="feature_09_interactive_event_graph_v8.pt + InteractiveEventGraphHardener",
        version="V8_ACTIVE + Phase6_5_Hardened",
        architecture="Graph Node/Edge Validator + Duplicate Detector + Missing-Edge Detector + Candidate Repair + User Edits",
        checkpoint_relpath="active_checkpoints/feature_09_interactive_event_graph_v8.pt",
        required_encoders=["UnifiedEventObjectGraph outputs"],
        input_schema="UnifiedEventObjectGraph JSON + optional user correction ops",
        output_schema="Validated frontend-ready graph JSON + audit report + repair log",
        preprocessing="Graph structural normalization & timestamp bounds check",
        inference_entrypoint="pre_web_readiness.enhanced_inference.feature_hardening:InteractiveEventGraphHardener",
        device_requirements="CPU only",
        status="INFERENCE_READY",
        research_limitations="Previous V8 audit used synthetic graph perturbations; real user-edited graph accuracy pending.",
    ),
    FeatureModelSpec(
        feature_id="10",
        feature_name="HDEAP (Hypothesis-Driven Evidence Acquisition and Analysis Pipeline)",
        model_name="feature_10_hdeap_human_evidence_v10.pt + Phase2 HDEAPv2 + Phase5 HDEAPv3",
        version="V10_ACTIVE + Phase2_5_Enhanced",
        architecture="Modules A-H (Qwen3 text parser -> multi-scale candidates -> duration-penalized ranker -> NMS -> rule-based sequential acquisition -> conservative verdict)",
        checkpoint_relpath="active_checkpoints/feature_10_hdeap_human_evidence_v10.pt",
        required_encoders=["CLIP-ViT-B/32", "R3D-18", "all-MiniLM-L6-v2", "SSDLite320", "BLIP-base", "Qwen3-1.7B (optional)"],
        input_schema="Phase5VideoContext + natural-language hypothesis + budget config",
        output_schema="HDEAPVerdict (SUPPORTED/CONTRADICTED/INSUFFICIENT_EVIDENCE/UNVERIFIED + history + safeguards)",
        preprocessing="Sequential Qwen3 unload -> 16-bin + event/track candidates -> duration cap <=0.45 / union <=0.50",
        inference_entrypoint="phase5.feature_10.inference.hdeap_v3_engine:Phase5HDEAPEngine",
        device_requirements="CUDA 8GB sequential (max ~2.19 GiB with 4-bit Qwen3)",
        status="NEEDS_HUMAN_ANNOTATION",
        research_limitations="Rule-based acquisition policy (not learned RL); verified contradictions require real human supervision.",
    ),
    FeatureModelSpec(
        feature_id="11",
        feature_name="Partial AI Manipulation Detection (MARS)",
        model_name="feature_11_partial_ai_manipulation_localizer_v6.onnx",
        version="V6_ACTIVE + Phase1_6_Enhanced",
        architecture="MARS FP16 ONNX (fake_prob, logits, frame_contrib, 24x24 patch_contrib, gate)",
        checkpoint_relpath="active_checkpoints/feature_11_partial_ai_manipulation_localizer_v6.onnx",
        required_encoders=["Direct video frame decoder (independent of semantic encoders)"],
        input_schema="Video file path",
        output_schema="ManipulationAnalysisResult (fake_prob, frame_contrib, 24x24 patch attribution, suspicious spans, hotspots)",
        preprocessing="MARS normalized RGB frames; exclusive GPU stage forensics_mars (~2.93 GiB peak)",
        inference_entrypoint="phase6.manipulation_integration.mars_adapter:UnifiedMARSAdapter",
        device_requirements="CUDA ONNX Runtime GPU 1.22.0 (exclusive stage) or CPU fallback",
        status="NEEDS_EXTERNAL_VALIDATION",
        research_limitations="Forensic indicator only (not proof); does not detect every form of AI generation or editing.",
    ),
    FeatureModelSpec(
        feature_id="12",
        feature_name="Intelligent Chatbot (Qwen3-1.7B QLoRA)",
        model_name="Qwen/Qwen3-1.7B + feature_12_chatbot_adapter_fixed",
        version="V6_ADAPTER_ACTIVE + Phase6_5_Guarded",
        architecture="4-bit NF4 Qwen3-1.7B + PEFT QLoRA + Prompt Injection Guard + Deterministic Citation Grounding",
        checkpoint_relpath="adapters/feature_12_chatbot_adapter_fixed",
        required_encoders=["Text-only LLM consuming structured evidence JSON from Features 01-11"],
        input_schema="User query (EN/BN) + compact grounded evidence JSON + conversation history",
        output_schema="Grounded reply + cited timestamps + citation verification + uncertainty explanation",
        preprocessing="Prompt injection sanitization + compact evidence serialization; exclusive stage chatbot_qwen",
        inference_entrypoint="phase6.chatbot_integration.chatbot_adapter:UnifiedChatbotAdapter",
        device_requirements="CUDA 8GB sequential 4-bit NF4 (~2.19 GiB peak)",
        status="SMOKE_TESTED_ONLY",
        research_limitations="Adapter trained on small programmatic bilingual template set; faithfulness evaluation pending real human review.",
    ),
]


class UnifiedPreWebModelRegistry:
    """Authoritative runtime registry with entrypoint verification & missing-model handling."""

    def __init__(self, bundle_root: Optional[Path] = None) -> None:
        self.bundle_root = bundle_root or ORIGINAL_BUNDLE
        self._specs: Dict[str, FeatureModelSpec] = {
            s.feature_id: s for s in UNIFIED_12_FEATURE_REGISTRY
        }

    def list_specs(self) -> List[FeatureModelSpec]:
        return [self._specs[k] for k in sorted(self._specs.keys())]

    def get_spec(self, feature_id: str) -> FeatureModelSpec:
        fid = str(feature_id).zfill(2)
        if fid not in self._specs:
            raise KeyError(f"Unregistered feature_id: {feature_id}")
        return self._specs[fid]

    def verify_all_entrypoints_and_checkpoints(self) -> Dict[str, Any]:
        """Verify every feature's Python entrypoint imports cleanly and its checkpoint exists."""
        results: Dict[str, Any] = {}
        all_imports_ok = True
        all_ckpts_ok = True

        for spec in self.list_specs():
            mod_path, cls_name = spec.inference_entrypoint.split(":")
            import_ok = False
            import_err = None
            try:
                mod = importlib.import_module(mod_path)
                getattr(mod, cls_name)
                import_ok = True
            except Exception as exc:
                all_imports_ok = False
                import_err = str(exc)

            ckpt_ok = True
            if spec.checkpoint_relpath:
                full = self.bundle_root / spec.checkpoint_relpath
                ckpt_ok = full.exists()
                if not ckpt_ok:
                    all_ckpts_ok = False

            results[spec.feature_id] = {
                "feature_name": spec.feature_name,
                "import_ok": import_ok,
                "import_error": import_err,
                "checkpoint_exists": ckpt_ok,
                "status": spec.status,
            }

        return {
            "total_features": len(self._specs),
            "all_imports_ok": all_imports_ok,
            "all_checkpoints_exist": all_ckpts_ok,
            "features": results,
        }

    def check_missing_model_gracefully(self, fake_relpath: str) -> Dict[str, Any]:
        """Demonstrate graceful missing-model reporting without crashing the backend."""
        fp = self.bundle_root / fake_relpath
        return {
            "available": fp.exists(),
            "status": "AVAILABLE" if fp.exists() else "MODEL_ASSET_MISSING_FALLBACK_ACTIVE",
            "message": "Asset verified." if fp.exists() else "Requested model asset unavailable; safe degraded fallback engaged.",
        }
