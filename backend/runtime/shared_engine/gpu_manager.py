"""Sequential GPU memory manager for 8 GB VRAM (NVIDIA RTX 3070 Laptop GPU).

Prevents loading multiple heavy foundation models simultaneously by tracking
active stages, explicitly unloading unused models, and recording VRAM telemetry.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, List, Optional


@dataclass
class VRAMSnapshot:
    label: str
    cuda_available: bool
    device_name: str
    allocated_mb: float
    reserved_mb: float
    max_allocated_mb: float
    total_mb: float
    free_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_vram_snapshot(label: str = "snapshot") -> VRAMSnapshot:
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            return VRAMSnapshot(
                label=label,
                cuda_available=True,
                device_name=torch.cuda.get_device_name(0),
                allocated_mb=round(torch.cuda.memory_allocated() / (1024 ** 2), 2),
                reserved_mb=round(torch.cuda.memory_reserved() / (1024 ** 2), 2),
                max_allocated_mb=round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
                total_mb=round(total_b / (1024 ** 2), 2),
                free_mb=round(free_b / (1024 ** 2), 2),
            )
    except Exception:
        pass
    return VRAMSnapshot(
        label=label,
        cuda_available=False,
        device_name="cpu",
        allocated_mb=0.0,
        reserved_mb=0.0,
        max_allocated_mb=0.0,
        total_mb=0.0,
        free_mb=0.0,
    )


def clear_gpu_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


class SequentialGPUManager:
    """Enforces mutually exclusive residency of heavy GPU stages on 8 GB VRAM.

    Stages:
        - 'perception': CLIP ViT-B/32, R3D-18, SSDLite320, OSNet, MiniLM
        - 'forensics_mars': MARS FP16 ONNX (~2.93 GiB peak)
        - 'chatbot_qwen': Qwen3-1.7B + QLoRA (~1.8-3.6 GiB)
    """

    def __init__(self, prefer_cuda: bool = True) -> None:
        self.prefer_cuda = prefer_cuda
        self._active_stage: Optional[str] = None
        self._unloaders: Dict[str, List[Callable[[], None]]] = {}
        self.telemetry: List[VRAMSnapshot] = []

    @property
    def device(self) -> str:
        if not self.prefer_cuda:
            return "cpu"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def record(self, label: str) -> VRAMSnapshot:
        snap = get_vram_snapshot(label)
        self.telemetry.append(snap)
        return snap

    def register_unloader(self, stage: str, fn: Callable[[], None]) -> None:
        self._unloaders.setdefault(stage, []).append(fn)

    def enter_stage(self, stage: str) -> VRAMSnapshot:
        if self._active_stage and self._active_stage != stage:
            self.unload_stage(self._active_stage)
        self._active_stage = stage
        return self.record(f"enter:{stage}")

    def unload_stage(self, stage: str) -> VRAMSnapshot:
        fns = self._unloaders.pop(stage, [])
        for fn in fns:
            try:
                fn()
            except Exception:
                pass
        if self._active_stage == stage:
            self._active_stage = None
        clear_gpu_cache()
        return self.record(f"unload:{stage}")

    def unload_all(self) -> VRAMSnapshot:
        for stage in list(self._unloaders.keys()):
            self.unload_stage(stage)
        self._active_stage = None
        clear_gpu_cache()
        return self.record("unload_all")

    def summary(self) -> Dict[str, Any]:
        peak_alloc = max((s.max_allocated_mb for s in self.telemetry), default=0.0)
        latest = get_vram_snapshot("current")
        return {
            "device": self.device,
            "active_stage": self._active_stage,
            "peak_allocated_mb": peak_alloc,
            "current": latest.to_dict(),
            "events": [s.to_dict() for s in self.telemetry[-20:]],
        }
