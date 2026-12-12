#!/usr/bin/env python3
"""
Download official upstream pretrained backbones required by SceneMindX into
SCENEMINDX_MODELS_DIR/shared_pretrained/ using official HuggingFace Hub and
Torchvision loaders. Never downloads from unofficial mirrors.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official SceneMindX pretrained backbones.")
    parser.add_argument(
        "--include-llm",
        action="store_true",
        help="Also download Qwen/Qwen3-1.7B (~3.4 GB) and Qwen/Qwen3-4B-Instruct-2507 (~7.5 GB).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    models_dir = Path(os.environ.get("SCENEMINDX_MODELS_DIR", str(repo_root / "models"))).resolve()
    hf_cache = models_dir / "shared_pretrained" / "hf_cache"
    torch_cache = models_dir / "shared_pretrained" / "torch_cache"
    blip_dir = models_dir / "shared_pretrained" / "blip_image_captioning_base"

    for d in (hf_cache, torch_cache, blip_dir):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HUB_CACHE"] = str(hf_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_cache)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["TORCH_HOME"] = str(torch_cache)
    token = os.environ.get("HF_TOKEN", "").strip() or None

    from huggingface_hub import snapshot_download

    hf_repos = [
        "openai/clip-vit-base-patch32",
        "sentence-transformers/all-MiniLM-L6-v2",
    ]
    if args.include_llm:
        hf_repos.extend([
            "Qwen/Qwen3-1.7B",
            "Qwen/Qwen3-4B-Instruct-2507",
        ])

    for repo_id in hf_repos:
        print(f"[HuggingFace] Downloading {repo_id} -> {hf_cache} ...")
        snapshot_download(repo_id=repo_id, cache_dir=str(hf_cache), token=token)

    print(f"[HuggingFace] Downloading Salesforce/blip-image-captioning-base -> {blip_dir} ...")
    snapshot_download(
        repo_id="Salesforce/blip-image-captioning-base",
        local_dir=str(blip_dir),
        token=token,
    )

    print(f"[Torchvision] Downloading R3D-18 (KINETICS400_V1) & SSDLite320 (COCO_V1) -> {torch_cache} ...")
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )
    from torchvision.models.video import R3D_18_Weights, r3d_18

    _ = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    _ = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1)

    print("\n[DONE] Official pretrained backbones downloaded successfully.")
    print(
        "[NOTE] Feature 11 MARS ONNX (758 MB) is an external deployment prerequisite. "
        "Place it at models/active_checkpoints/feature_11_partial_ai_manipulation_localizer_v6.onnx "
        "and run `python scripts/verify_models.py` to confirm SHA256."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
