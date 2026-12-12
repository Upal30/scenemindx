"""Portable model registry & cache resolver for SceneMindX Release.

Resolves active checkpoints, QLoRA adapters, and shared pretrained caches
relative to SCENEMINDX_MODELS_DIR (default: <repo_root>/models) with zero
hardcoded local machine paths.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(
    os.environ.get("SCENEMINDX_ROOT", str(Path(__file__).resolve().parents[3]))
).resolve()
DEFAULT_MODELS_DIR = REPO_ROOT / "models"


def get_bundle_root() -> Path:
    env_val = os.environ.get("SCENEMINDX_MODELS_DIR") or os.environ.get("SCENEMINDX_BUNDLE_ROOT")
    if env_val:
        return Path(env_val).resolve()
    return DEFAULT_MODELS_DIR.resolve()


def configure_offline_cache(bundle_root: Optional[Path] = None, offline: bool = True) -> Dict[str, str]:
    """Configure HuggingFace and Torchvision caches before importing torch/transformers."""
    root = Path(bundle_root) if bundle_root else get_bundle_root()
    hf_cache = root / "shared_pretrained" / "hf_cache"
    torch_cache = root / "shared_pretrained" / "torch_cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    torch_cache.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HUB_CACHE"] = str(hf_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_cache)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["TORCH_HOME"] = str(torch_cache)
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["USE_KERNELS"] = "0"

    return {
        "bundle_root": str(root),
        "HF_HUB_CACHE": os.environ["HF_HUB_CACHE"],
        "TORCH_HOME": os.environ["TORCH_HOME"],
        "offline": str(offline),
    }


def _resolve_hf_snapshot(hf_cache: Path, repo_dir: str) -> Optional[Path]:
    base = hf_cache / repo_dir
    ref_main = base / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        snap = base / "snapshots" / rev
        if snap.is_dir():
            return snap
    snaps = base / "snapshots"
    if snaps.is_dir():
        children = sorted(p for p in snaps.iterdir() if p.is_dir())
        if children:
            return children[0]
    return None


@dataclass
class AssetStatus:
    name: str
    kind: str
    path: Optional[str]
    exists: bool
    size_bytes: int = 0
    details: Dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    """Portable resolver for SceneMindX active checkpoints and shared pretrained backbones."""

    def __init__(self, bundle_root: Optional[Path] = None) -> None:
        self.bundle_root = Path(bundle_root) if bundle_root else get_bundle_root()
        candidates = [
            self.bundle_root / "active_checkpoints" / "ACTIVE_MODELS.json",
            self.bundle_root / "models" / "ACTIVE_MODELS.json",
        ]
        self.active_manifest_path = next((c for c in candidates if c.is_file()), candidates[0])
        self._active_manifest: Dict[str, Any] = {}
        if self.active_manifest_path.is_file():
            self._active_manifest = json.loads(
                self.active_manifest_path.read_text(encoding="utf-8")
            )

    @property
    def hf_cache(self) -> Path:
        p = self.bundle_root / "shared_pretrained" / "hf_cache"
        return p if p.exists() else (self.bundle_root / "pretrained" / "hf_cache")

    @property
    def torch_cache(self) -> Path:
        p = self.bundle_root / "shared_pretrained" / "torch_cache"
        return p if p.exists() else (self.bundle_root / "pretrained" / "torch_cache")

    def clip_snapshot(self) -> Optional[Path]:
        return _resolve_hf_snapshot(self.hf_cache, "models--openai--clip-vit-base-patch32")

    def minilm_snapshot(self) -> Optional[Path]:
        return _resolve_hf_snapshot(
            self.hf_cache, "models--sentence-transformers--all-MiniLM-L6-v2"
        )

    def qwen3_snapshot(self) -> Optional[Path]:
        return _resolve_hf_snapshot(self.hf_cache, "models--Qwen--Qwen3-1.7B")

    def r3d18_weights(self) -> Path:
        return self.torch_cache / "hub" / "checkpoints" / "r3d_18-b3b3357e.pth"

    def ssdlite320_weights(self) -> Path:
        return (
            self.torch_cache
            / "hub"
            / "checkpoints"
            / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
        )

    def osnet_onnx(self) -> Path:
        p = self.bundle_root / "shared_pretrained" / "osnet_ain_msmt17.onnx"
        return p if p.exists() else (self.bundle_root / "pretrained" / "osnet_ain_msmt17.onnx")

    def mars_serving_json(self) -> Path:
        p = self.bundle_root / "shared_pretrained" / "mars" / "serving.json"
        return p if p.exists() else (self.bundle_root / "pretrained" / "mars" / "serving.json")

    def mars_usual_ranges_json(self) -> Path:
        p = self.bundle_root / "shared_pretrained" / "mars" / "usual_ranges.fp16.json"
        return p if p.exists() else (self.bundle_root / "pretrained" / "mars" / "usual_ranges.fp16.json")

    def feature_entry(self, key: str) -> Dict[str, Any]:
        return dict(self._active_manifest.get("features", {}).get(key, {}))

    def feature_checkpoint(self, key: str, proxy: bool = False) -> Optional[Path]:
        entry = self.feature_entry(key)
        if not entry:
            return None
        field_name = "proxy_checkpoint" if proxy else ("adapter_dir" if "adapter_dir" in entry else "checkpoint")
        rel = entry.get(field_name)
        return (self.bundle_root / rel) if rel else None

    def inventory_pretrained(self) -> Dict[str, AssetStatus]:
        items = {
            "clip_vit_b32": ("hf_snapshot", self.clip_snapshot()),
            "r3d_18": ("torch_ckpt", self.r3d18_weights()),
            "all_minilm_l6_v2": ("hf_snapshot", self.minilm_snapshot()),
            "osnet_ain_msmt17": ("onnx", self.osnet_onnx()),
            "ssdlite320_mobilenet_v3": ("torch_ckpt", self.ssdlite320_weights()),
            "mars_onnx": ("onnx", self.feature_checkpoint("11")),
            "qwen3_1_7b_base": ("hf_snapshot", self.qwen3_snapshot()),
            "qwen3_1_7b_lora_adapter": ("peft_adapter", self.feature_checkpoint("12")),
        }
        out: Dict[str, AssetStatus] = {}
        for name, (kind, p) in items.items():
            exists = bool(p and p.exists())
            size = 0
            if exists and p is not None:
                size = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            out[name] = AssetStatus(
                name=name,
                kind=kind,
                path=str(p) if p else None,
                exists=exists,
                size_bytes=size,
            )
        return out

    def inventory_features(self) -> Dict[str, AssetStatus]:
        keys = ["01", "02", "03", "04", "05", "06", "07", "videoqa", "08", "09", "10", "10_proxy", "11", "12"]
        out: Dict[str, AssetStatus] = {}
        for k in keys:
            entry = self.feature_entry(k)
            p = self.feature_checkpoint(k)
            exists = bool(p and p.exists())
            size = 0
            if exists and p is not None:
                size = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            out[k] = AssetStatus(
                name=f"feature_{k}",
                kind=str(entry.get("version", "unknown")),
                path=str(p) if p else None,
                exists=exists,
                size_bytes=size,
                details={"version": entry.get("version"), "runtime": entry.get("runtime")},
            )
        return out
