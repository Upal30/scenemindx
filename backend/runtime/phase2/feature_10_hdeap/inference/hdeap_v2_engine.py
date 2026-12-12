"""Unified Phase 2 HDEAP v2 Inference Engine (Modules A–H).

Enforces sequential 8 GB GPU loading:
  1. Module A (optional Qwen3-1.7B text-only hypothesis parser) -> unloads Qwen3 cleanly!
  2. SharedVideoEngine perception (CLIP + R3D-18 + SSDLite320 + OSNet + MiniLM; cached per video!)
  3. Module B (Multi-scale candidate generation using V10 + V8 + shared embeddings)
  4. Module C (Evidence ranking with duration penalty, uncertainty, temporal NMS)
  5. Modules D–H (Supporting/contradiction analysis, sequential acquisition, stopping, verification)
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from phase2.feature_10_hdeap.evidence_engine.candidate_generator import MultiScaleCandidateGenerator
from phase2.feature_10_hdeap.evidence_engine.evidence_analyzer import EvidenceAnalyzer
from phase2.feature_10_hdeap.evidence_engine.hypothesis_parser import HypothesisParser
from phase2.feature_10_hdeap.evidence_engine.ranking_engine import EvidenceRankingEngine
from phase2.feature_10_hdeap.evidence_engine.schemas import (
    AnalyzedEvidenceItem,
    HDEAPBudgetConfig,
    HDEAPVerdict,
)
from phase2.feature_10_hdeap.evidence_engine.sequential_acquisition import SequentialAcquisitionEngine
from pretrained.registry import ModelRegistry, configure_offline_cache
from shared_engine.gpu_manager import SequentialGPUManager
from shared_engine.representation_bus import SharedVideoEngine, SharedVideoRepresentation


class HDEAPv2Engine:
    """Research-grade modular HDEAP Phase 2 investigation engine."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        gpu_manager: Optional[SequentialGPUManager] = None,
        shared_engine: Optional[SharedVideoEngine] = None,
        offline: bool = True,
        prefer_cuda: bool = True,
        prefer_4bit_llm: bool = True,
    ) -> None:
        self.registry = registry or ModelRegistry()
        configure_offline_cache(self.registry.bundle_root, offline=offline)
        self.gpu = gpu_manager or (
            shared_engine.gpu if shared_engine else SequentialGPUManager(prefer_cuda=prefer_cuda)
        )
        self.engine = shared_engine or SharedVideoEngine(
            registry=self.registry, gpu_manager=self.gpu, offline=offline
        )
        self.parser = HypothesisParser(
            registry=self.registry,
            gpu_manager=self.gpu,
            offline=offline,
            prefer_4bit=prefer_4bit_llm,
        )
        self.candidate_gen = MultiScaleCandidateGenerator(
            registry=self.registry, engine=self.engine
        )
        self.ranker = EvidenceRankingEngine()
        self.analyzer = EvidenceAnalyzer()
        self.acquisition = SequentialAcquisitionEngine(analyzer=self.analyzer)

    def investigate(
        self,
        hypothesis: str,
        video_path: Optional[str | Path] = None,
        rep: Optional[SharedVideoRepresentation] = None,
        question: Optional[str] = None,
        competing_hypothesis: Optional[str] = None,
        budget: Optional[HDEAPBudgetConfig] = None,
        use_qwen_parser: bool = True,
        run_detection: bool = True,
        human_verified_contradictions: Optional[List[AnalyzedEvidenceItem]] = None,
        human_verified_support: Optional[List[AnalyzedEvidenceItem]] = None,
    ) -> HDEAPVerdict:
        if rep is None and video_path is None:
            raise ValueError("Either video_path or an existing SharedVideoRepresentation must be provided.")

        cfg = budget or HDEAPBudgetConfig()

        # Module A: Parse hypothesis text first (unloads Qwen3 before perception encoders load!)
        structured_hyp = self.parser.parse(
            hypothesis=hypothesis,
            question=question,
            use_llm=use_qwen_parser,
            unload_after=True,
        )

        # Shared Representation Bus (single-pass decode; cached across multiple hypotheses on same video)
        if rep is None:
            assert video_path is not None
            rep = self.engine.process_video(video_path, run_detection=run_detection)

        # Module B: Multi-scale candidate generation
        candidates = self.candidate_gen.generate(
            structured_hyp=structured_hyp,
            rep=rep,
            budget=cfg,
            competing_hypothesis=competing_hypothesis,
        )

        # Module C: Evidence ranking with duration penalty & uncertainty
        ranked = self.ranker.rank(candidates=candidates, budget=cfg)

        # Modules D–H: Supporting/contradiction analysis, sequential acquisition, stopping & verification
        verdict = self.acquisition.acquire_and_verify(
            video_id=rep.metadata.video_id,
            video_duration_seconds=rep.metadata.duration_seconds,
            structured_hyp=structured_hyp,
            ranked_candidates=ranked,
            budget=cfg,
            human_verified_contradictions=human_verified_contradictions,
            human_verified_support=human_verified_support,
            vram_summary=self.gpu.summary(),
        )
        return verdict

    def release_gpu(self) -> dict:
        self.gpu.unload_all()
        return self.gpu.summary()
