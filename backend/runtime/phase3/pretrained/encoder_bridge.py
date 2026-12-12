"""
Phase 3 Pretrained Model Bridge (Read-Only Reuse of Phase 1 & Original Weights).

Reuses:
  - Phase 1 SharedVideoEngine (CLIP ViT-B/32, R3D-18, SSDLite320, OSNet, all-MiniLM-L6-v2)
  - Phase 1 SequentialGPUManager (strict 8 GB VRAM stage exclusivity)
  - Optional text-only Qwen3-1.7B + QLoRA adapter (never loaded alongside CLIP/R3D)

Never modifies original checkpoints, Phase 1, or Phase 2 files.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ENHANCED_ROOT = Path(__file__).resolve().parents[2]
if str(ENHANCED_ROOT) not in sys.path:
    sys.path.insert(0, str(ENHANCED_ROOT))

from pretrained.registry import ModelRegistry, configure_offline_cache
from shared_engine.gpu_manager import SequentialGPUManager
from shared_engine.representation_bus import SharedVideoEngine, SharedVideoRepresentation


class Phase3PretrainedBridge:
    """Shared sequential-GPU pretrained access for Phase 3 Features 02, 03, and 07."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        gpu_manager: Optional[SequentialGPUManager] = None,
        shared_engine: Optional[SharedVideoEngine] = None,
        offline: bool = True,
        prefer_cuda: bool = True,
    ) -> None:
        self.registry = registry or ModelRegistry()
        configure_offline_cache(self.registry.bundle_root, offline=offline)
        self.offline = offline
        self.gpu = gpu_manager or (
            shared_engine.gpu
            if shared_engine is not None
            else SequentialGPUManager(prefer_cuda=prefer_cuda)
        )
        self.shared_engine = shared_engine or SharedVideoEngine(
            registry=self.registry,
            gpu_manager=self.gpu,
            offline=offline,
        )
        self._vram_profiles: List[Dict[str, Any]] = []

    def profile_vram(self, stage_label: str) -> Dict[str, Any]:
        """Record GPU memory snapshot after a processing stage."""
        snap = self.gpu.record(stage_label)
        info = snap.to_dict()
        self._vram_profiles.append(info)
        return info

    def get_video_representation(
        self,
        video_path: str | Path,
        run_detection: bool = True,
    ) -> SharedVideoRepresentation:
        """Decode and encode a video once via Phase 1 SharedVideoEngine (cached)."""
        # Ensure Qwen3 is never co-resident with visual encoders
        if self.gpu.summary().get("active_stage") == "chatbot_qwen":
            self.gpu.unload_stage("chatbot_qwen")
        rep = self.shared_engine.process_video(video_path, run_detection=run_detection)
        self.profile_vram("phase3_shared_perception")
        return rep

    def encode_texts_minilm(self, texts: List[str]) -> torch.Tensor:
        """Encode event/query texts with frozen all-MiniLM-L6-v2 (384-d L2-normalized)."""
        if not texts:
            return torch.zeros((0, 384), dtype=torch.float32)
        with torch.inference_mode():
            emb = self.shared_engine.encode_texts_minilm(texts)
        return torch.as_tensor(emb, dtype=torch.float32)

    def encode_texts_clip(self, texts: List[str]) -> torch.Tensor:
        """Encode event/query texts with frozen CLIP ViT-B/32 (512-d L2-normalized)."""
        if not texts:
            return torch.zeros((0, 512), dtype=torch.float32)
        with torch.inference_mode():
            emb = self.shared_engine.encode_texts_clip(texts)
        return torch.as_tensor(emb, dtype=torch.float32)

    def release_gpu(self) -> Dict[str, Any]:
        """Unload all active GPU stages and return final VRAM summary."""
        self.gpu.unload_all()
        return self.gpu.summary()

    def vram_report(self) -> Dict[str, Any]:
        summary = self.gpu.summary()
        summary["phase3_stage_profiles"] = list(self._vram_profiles[-20:])
        return summary
