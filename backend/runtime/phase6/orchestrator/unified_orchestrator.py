"""
Phase 6 Unified SceneMindX Intelligence Orchestrator.

Central coordinator connecting all 12 SceneMindX features across Phases 1–5:
  - Intelligent Query Router + Registered Manifest Validation
  - Dependency-aware selective execution (avoids running all 12 features unnecessarily)
  - Shared Phase 5 Intelligence Bus (single video decode + Phase 4 perception + Phase 3 temporal tokens)
  - Unified Temporal Memory (strict per-video isolation)
  - Cross-Feature Reasoning + Unified Event-Object Graph + Evidence Fusion + Confidence Engine
  - Sequential 8 GB VRAM GPU Orchestration (Perception -> MARS -> Qwen3)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ENHANCED_ROOT = Path(__file__).resolve().parents[2]
if str(ENHANCED_ROOT) not in sys.path:
    sys.path.insert(0, str(ENHANCED_ROOT))

from phase5.feature_01.inference.timeline_engine import Phase5EventTimelineEngine
from phase5.feature_02.inference.engine import Phase5MultiEventEngine
from phase5.feature_03.inference.engine import Phase5EventSequenceEngine
from phase5.feature_06.inference.event_object_engine import Phase5EventObjectEngine
from phase5.feature_07.inference.engine import Phase5EventChainEngine
from phase5.feature_08.inference.replay_engine import Phase5EventReplayEngine
from phase5.feature_10.inference.hdeap_v3_engine import Phase5HDEAPEngine
from phase5.shared_modules.intelligence_bus import Phase5IntelligenceBus, Phase5VideoContext
from phase6.chatbot_integration.chatbot_adapter import UnifiedChatbotAdapter
from phase6.cross_feature_reasoning.reasoner import CrossFeatureReasoningEngine
from phase6.gpu_orchestrator.gpu_orchestrator import UnifiedGPUOrchestrator
from phase6.manipulation_integration.mars_adapter import UnifiedMARSAdapter
from phase6.query_router.router import IntelligentQueryRouter
from phase6.schemas.contracts import (
    ManipulationAnalysisResult,
    RequestMode,
)
from phase6.temporal_memory.memory import UnifiedTemporalMemory


class UnifiedSceneMindOrchestrator:
    """Centralized SceneMindX Phase 6 video intelligence orchestrator."""

    def __init__(
        self,
        offline: bool = True,
        prefer_cuda: bool = True,
        enable_blip: bool = True,
    ) -> None:
        self.bus = Phase5IntelligenceBus(
            offline=offline, prefer_cuda=prefer_cuda, enable_blip=enable_blip
        )
        self.gpu_orch = UnifiedGPUOrchestrator(gpu_manager=self.bus.gpu, prefer_cuda=prefer_cuda)
        self.router = IntelligentQueryRouter()
        self.memory = UnifiedTemporalMemory(ttl_seconds=3600.0)
        self.reasoner = CrossFeatureReasoningEngine()
        self.mars = UnifiedMARSAdapter(registry=self.bus.registry, gpu_orch=self.gpu_orch)
        self.chatbot = UnifiedChatbotAdapter(
            registry=self.bus.registry, gpu_orch=self.gpu_orch, offline=offline, prefer_4bit=True
        )
        self._video_paths: Dict[str, str] = {}

    def _get_or_build_context(
        self,
        video_path: str | Path,
        evidence_db_path: Optional[str | Path] = None,
        max_sampled_frames: int = 16,
    ) -> Phase5VideoContext:
        self.gpu_orch.acquire_stage("perception")
        ctx = self.bus.build_context(
            video_path=video_path,
            evidence_db_path=evidence_db_path,
            max_sampled_frames=max_sampled_frames,
            caption_stride=4,
        )
        self._video_paths[ctx.video_id] = str(Path(video_path).resolve())
        self.gpu_orch.release_stage("perception")
        return ctx

    def execute_query(
        self,
        video_path: str | Path,
        query: str,
        explicit_features: Optional[Sequence[str]] = None,
        request_mode: Optional[RequestMode] = None,
        hypothesis: Optional[str] = None,
        use_live_llm_chatbot: bool = False,
        evidence_db_path: Optional[str | Path] = None,
        max_sampled_frames: int = 16,
    ) -> Dict[str, Any]:
        """Route, plan, execute required features only, fuse evidence, and respond."""
        plan = self.router.build_plan(
            query=query,
            explicit_features=explicit_features,
            request_mode=request_mode,
            include_chatbot_explanation=True,
        )

        # Build perception context ONLY if at least one perception/temporal feature is in the plan
        needs_perception = any(fid not in {"11", "12"} for fid in plan.selected_features)
        ctx: Optional[Phase5VideoContext] = None
        if needs_perception:
            ctx = self._get_or_build_context(
                video_path=video_path,
                evidence_db_path=evidence_db_path,
                max_sampled_frames=max_sampled_frames,
            )
            video_id = ctx.video_id
            duration = ctx.video_duration_seconds
        else:
            # Manipulation-only path (e.g. Feature 11 only) avoids running BLIP/SSDLite/R3D
            from shared_engine.video_decoder import compute_video_fingerprint

            video_id = compute_video_fingerprint(Path(video_path))
            duration = 0.0

        bucket = self.memory.get_or_create(video_id, duration_seconds=duration)
        if ctx is not None:
            bucket.evidence_store_path = ctx.perception.evidence_store_path
            bucket.tracks = [t.model_dump() for t in ctx.perception.tracks]

        feature_outputs: Dict[str, Any] = {}
        mars_result: Optional[ManipulationAnalysisResult] = None

        for step in plan.steps:
            fid = step.feature_id
            try:
                if fid == "01" and ctx is not None:
                    out = Phase5EventTimelineEngine().build_timeline(ctx)
                    feature_outputs["01"] = out
                    bucket.events = out.get("timeline", [])
                elif fid == "02" and ctx is not None:
                    feature_outputs["02"] = Phase5MultiEventEngine().run(ctx, question=query)
                elif fid == "03" and ctx is not None:
                    feature_outputs["03"] = Phase5EventSequenceEngine().run(ctx)
                elif fid == "04" and ctx is not None:
                    # Temporal relationship graph view derived from Feature 02 / Phase 3 graph
                    f02 = feature_outputs.get("02") or Phase5MultiEventEngine().run(ctx)
                    feature_outputs["04"] = f02["temporal_relation_graph"]
                    bucket.temporal_relations = f02["temporal_relation_graph"].get("edges", [])
                elif fid == "05" and ctx is not None:
                    feature_outputs["05"] = {
                        "feature": "feature_05_object_memory",
                        "video_id": video_id,
                        "tracks": [t.model_dump() for t in ctx.perception.tracks],
                        "identity_hypotheses": [h.model_dump() for h in ctx.perception.identity_hypotheses],
                    }
                    bucket.objects = feature_outputs["05"]["identity_hypotheses"]
                elif fid == "06" and ctx is not None:
                    feature_outputs["06"] = Phase5EventObjectEngine().run(ctx)
                elif fid == "07" and ctx is not None:
                    feature_outputs["07"] = Phase5EventChainEngine().run(ctx)
                elif fid == "08" and ctx is not None:
                    feature_outputs["08"] = Phase5EventReplayEngine(bus=self.bus).retrieve_moments(
                        ctx, query=query, top_k=3
                    )
                elif fid == "09" and ctx is not None:
                    feature_outputs["09"] = {
                        "feature": "feature_09_interactive_event_graph",
                        "video_id": video_id,
                        "editable": True,
                        "note": "Populated via UnifiedEventObjectGraph.",
                    }
                elif fid == "10" and ctx is not None:
                    feature_outputs["10"] = Phase5HDEAPEngine().investigate(
                        ctx,
                        hypothesis=hypothesis or query,
                        question=query,
                        use_qwen_parser=False,
                    )
                elif fid == "11":
                    mars_result = self.mars.analyze(video_id=video_id, video_path=video_path)
                    feature_outputs["11"] = mars_result.model_dump()
            except Exception as exc:
                feature_outputs[fid] = {"error": str(exc), "feature_id": fid}

        # Cross-feature reasoning, graph fusion, evidence fusion, and confidence assessment
        non_chat_expected = [f for f in plan.selected_features if f != "12"]
        reasoning = self.reasoner.reason(
            video_id=video_id,
            video_duration_seconds=max(duration, 1e-3),
            expected_features=non_chat_expected,
            feature_outputs=feature_outputs,
            manipulation_result=mars_result,
        )

        # Persist fused evidence & feature outputs into per-video isolated memory
        bucket.feature_outputs.update(feature_outputs)
        self.memory.add_evidence(
            video_id, self.reasoner.extract_evidence_items(video_id, feature_outputs)
        )

        # Feature 12: Bilingual evidence-grounded chatbot explanation
        chatbot_out = None
        if "12" in plan.selected_features:
            chatbot_out = self.chatbot.answer(
                video_id=video_id,
                question=query,
                language=plan.detected_language,
                reasoning_output=reasoning,
                history=bucket.conversation_turns[-4:],
                use_live_llm=use_live_llm_chatbot,
            )
            feature_outputs["12"] = chatbot_out
            self.memory.record_turn(video_id, query, chatbot_out["reply"])

        return {
            "phase": "PHASE_6_UNIFIED_INTELLIGENCE",
            "video_id": video_id,
            "video_duration_seconds": duration,
            "execution_plan": plan.model_dump(),
            "feature_outputs": feature_outputs,
            "cross_feature_reasoning": reasoning,
            "chatbot_response": chatbot_out,
            "gpu_telemetry": self.gpu_orch.telemetry(),
        }

    def release_gpu(self) -> Dict[str, Any]:
        self.bus.release_gpu()
        return self.gpu_orch.release_all()
