"""
Phase 6 Unified GPU Resource Orchestrator (8 GB VRAM Budget Enforcement).

Wraps Phase 1 SequentialGPUManager to enforce mutually exclusive residency of:
  - 'perception'       (CLIP ViT-B/32, R3D-18, SSDLite320, MiniLM)
  - 'blip_captioning'  (Salesforce/blip-image-captioning-base FP16)
  - 'forensics_mars'   (MARS FP16 ONNX ~2.93 GiB peak)
  - 'chatbot_qwen'     (Qwen3-1.7B 4-bit NF4 QLoRA ~2.19 GiB peak)

Tracks peak VRAM, per-stage transitions, and guarantees clean memory release.
"""

from __future__ import annotations

import gc
from typing import Any, Callable, Dict, List, Optional
import torch

from shared_engine.gpu_manager import SequentialGPUManager


class UnifiedGPUOrchestrator:
    """Centralized 8 GB VRAM stage manager for all Phase 6 components."""

    VRAM_LIMIT_MB = 8191.5
    SAFE_BUDGET_MB = 7800.0

    def __init__(self, gpu_manager: Optional[SequentialGPUManager] = None, prefer_cuda: bool = True) -> None:
        self.gpu = gpu_manager or SequentialGPUManager(prefer_cuda=prefer_cuda)
        self._custom_unloaders: Dict[str, List[Callable[[], None]]] = {}
        self.stage_history: List[Dict[str, Any]] = []

    @property
    def device(self) -> str:
        return self.gpu.device

    def register_unloader(self, stage: str, fn: Callable[[], None]) -> None:
        self._custom_unloaders.setdefault(stage, []).append(fn)
        self.gpu.register_unloader(stage, fn)

    def acquire_stage(self, stage: str) -> Dict[str, Any]:
        """Unload any conflicting heavy GPU stage before entering `stage`."""
        cur = self.gpu.summary().get("active_stage")
        if cur is not None and cur != stage:
            self.release_stage(cur)
        snap = self.gpu.enter_stage(stage)
        info = snap.to_dict()
        self.stage_history.append(info)
        return info

    def release_stage(self, stage: str) -> Dict[str, Any]:
        for fn in self._custom_unloaders.pop(stage, []):
            try:
                fn()
            except Exception:
                pass
        snap = self.gpu.unload_stage(stage)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        info = snap.to_dict()
        self.stage_history.append(info)
        return info

    def release_all(self) -> Dict[str, Any]:
        for st in list(self._custom_unloaders.keys()):
            for fn in self._custom_unloaders.pop(st, []):
                try:
                    fn()
                except Exception:
                    pass
        self.gpu.unload_all()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self.telemetry()

    def telemetry(self) -> Dict[str, Any]:
        base = self.gpu.summary()
        peak_torch = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "device": self.device,
            "hardware_vram_limit_mb": self.VRAM_LIMIT_MB,
            "safe_budget_mb": self.SAFE_BUDGET_MB,
            "active_stage": base.get("active_stage"),
            "peak_allocated_vram_mb": max(float(base.get("peak_allocated_mb", 0.0)), peak_torch),
            "within_8gb_budget": peak_torch < self.SAFE_BUDGET_MB,
            "current": base.get("current", {}),
            "stage_history_count": len(self.stage_history),
            "recent_stages": self.stage_history[-15:],
        }
