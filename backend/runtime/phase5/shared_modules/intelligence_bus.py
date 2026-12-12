"""
Phase 5 Shared Intelligence Bus.

Unifies Phase 1 (SharedVideoEngine + SequentialGPUManager), Phase 3 (TemporalTokenBuilder),
and Phase 4 (SharedPerceptionEngine + VisualEvidenceStore) into a single cached video
context consumable by all 7 upgraded Phase 5 features (01, 02, 03, 06, 07, 08, 10)
with zero duplicate video decoding and strict 8 GB VRAM sequential discipline.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ENHANCED_ROOT = Path(__file__).resolve().parents[2]
if str(ENHANCED_ROOT) not in sys.path:
    sys.path.insert(0, str(ENHANCED_ROOT))

from phase3.pretrained.encoder_bridge import Phase3PretrainedBridge
from phase3.shared_temporal_engine.token_builder import (
    EventRepresentationStore,
    TemporalTokenBuilder,
)
from phase4.inference.shared_perception_engine import (
    SharedPerceptionEngine,
    UnifiedPerceptionOutput,
)
from pretrained.registry import ModelRegistry, configure_offline_cache
from shared_engine.gpu_manager import SequentialGPUManager
from shared_engine.representation_bus import SharedVideoEngine


@dataclass
class Phase5VideoContext:
    """Single-pass video intelligence bundle shared across Features 01, 02, 03, 06, 07, 08, 10."""

    video_id: str
    video_path: str
    video_duration_seconds: float
    perception: UnifiedPerceptionOutput
    temporal_store: EventRepresentationStore

    def summary(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "video_duration_seconds": self.video_duration_seconds,
            "num_perception_events": len(self.perception.event_descriptions),
            "num_temporal_tokens": self.temporal_store.num_events,
            "num_detections": len(self.perception.detections),
            "num_tracks": len(self.perception.tracks),
            "num_actions": len(self.perception.actions),
            "num_captions": len(self.perception.frame_captions),
            "evidence_store_path": self.perception.evidence_store_path,
        }


class Phase5IntelligenceBus:
    """Orchestrates shared perception + temporal token construction once per video."""

    def __init__(
        self,
        offline: bool = True,
        prefer_cuda: bool = True,
        enable_blip: bool = True,
    ) -> None:
        self.registry = ModelRegistry()
        configure_offline_cache(self.registry.bundle_root, offline=offline)
        self.gpu = SequentialGPUManager(prefer_cuda=prefer_cuda)
        self.shared_video_engine = SharedVideoEngine(
            registry=self.registry, gpu_manager=self.gpu, offline=offline
        )
        self.perception_engine = SharedPerceptionEngine(
            registry=self.registry,
            gpu_manager=self.gpu,
            shared_video_engine=self.shared_video_engine,
            offline=offline,
            prefer_cuda=prefer_cuda,
            enable_blip=enable_blip,
        )
        self.p3_bridge = Phase3PretrainedBridge(
            registry=self.registry,
            gpu_manager=self.gpu,
            shared_engine=self.shared_video_engine,
            offline=offline,
            prefer_cuda=prefer_cuda,
        )
        self.token_builder = TemporalTokenBuilder(bridge=self.p3_bridge)
        self._context_cache: Dict[str, Phase5VideoContext] = {}

    def build_context(
        self,
        video_path: str | Path,
        evidence_db_path: Optional[str | Path] = None,
        max_sampled_frames: int = 16,
        caption_stride: int = 4,
    ) -> Phase5VideoContext:
        key = str(Path(video_path).resolve())
        if key in self._context_cache:
            return self._context_cache[key]

        perception = self.perception_engine.process_video(
            video_path=video_path,
            evidence_db_path=evidence_db_path,
            max_sampled_frames=max_sampled_frames,
            caption_stride=caption_stride,
            run_shared_phase1_rep=True,
        )

        # Build aligned Phase 3 EventRepresentationStore using Phase 4's rich BLIP+R3D+object descriptions
        custom_events = [
            {
                "start_seconds": ev.start_seconds,
                "end_seconds": ev.end_seconds,
                "description": ev.event_description,
                "proposal_source": "phase4_blip_r3d_ssdlite_aggregation",
                "confidence": ev.confidence,
            }
            for ev in perception.event_descriptions
        ]
        assert perception.shared_video_rep is not None
        temporal_store = self.token_builder.build_from_representation(
            rep=perception.shared_video_rep,
            custom_events=custom_events,
        )
        # Release MiniLM/CLIP after encoding tokens to keep VRAM clean
        self.gpu.unload_all()

        ctx = Phase5VideoContext(
            video_id=perception.video_id,
            video_path=perception.video_path,
            video_duration_seconds=perception.video_duration_seconds,
            perception=perception,
            temporal_store=temporal_store,
        )
        self._context_cache[key] = ctx
        return ctx

    def release_gpu(self) -> Dict[str, Any]:
        return self.perception_engine.release_gpu()
