#!/usr/bin/env python3
"""
Verify SceneMindX model manifest schema, bundled active checkpoint SHA256 hashes,
and local availability of external pretrained assets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SceneMindX model manifest and SHA256SUMS.")
    parser.add_argument(
        "--bundled-only",
        action="store_true",
        help="Verify only git-bundled checkpoints and manifest schema (safe for CI without external downloads).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = repo_root / "models" / "manifest.json"
    if not manifest_path.is_file():
        print(f"[FAIL] Missing manifest: {manifest_path}")
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = manifest.get("models", [])
    if not models:
        print("[FAIL] models/manifest.json contains no model entries.")
        return 1

    required_keys = {
        "model_id",
        "feature_id",
        "model_name",
        "architecture",
        "active_version",
        "checkpoint_filename",
        "relative_path",
        "source",
        "license",
        "redistribution_status",
        "download_method",
        "required",
        "runtime_device_preference",
    }

    failures = 0
    bundled_ok = 0
    external_present = 0
    external_missing = 0

    for entry in models:
        missing_k = required_keys - set(entry.keys())
        if missing_k:
            print(f"[FAIL] Manifest entry {entry.get('model_id')} missing keys: {sorted(missing_k)}")
            failures += 1
            continue

        redist = entry["redistribution_status"]
        rel_path = entry["relative_path"]
        expected_sha = entry.get("sha256")
        target = repo_root / rel_path

        if redist == "bundled_in_repo":
            if not target.is_file():
                print(f"[FAIL] Missing bundled checkpoint: {rel_path}")
                failures += 1
                continue
            actual_sha = sha256_file(target)
            if expected_sha and actual_sha != expected_sha:
                print(f"[FAIL] SHA256 mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}")
                failures += 1
                continue
            bundled_ok += 1
            print(f"[OK]   Bundled  {entry['model_id']:32s} SHA256={actual_sha[:16]}...")
        elif redist == "bundled_via_git_lfs":
            weight_file = target / entry["checkpoint_filename"] if target.is_dir() else target
            if weight_file.is_file():
                # Git LFS pointer files are tiny (< 1 KB); skip hash check if only pointer in CI
                if weight_file.stat().st_size > 1024:
                    actual_sha = sha256_file(weight_file)
                    if expected_sha and actual_sha != expected_sha:
                        print(f"[FAIL] SHA256 mismatch for LFS file {weight_file}")
                        failures += 1
                        continue
                    print(f"[OK]   Git-LFS  {entry['model_id']:32s} SHA256={actual_sha[:16]}...")
                else:
                    print(f"[INFO] Git-LFS pointer present (run `git lfs pull`): {weight_file.name}")
                bundled_ok += 1
            else:
                print(f"[FAIL] Missing Git-LFS adapter: {weight_file}")
                failures += 1
        else:
            if target.exists() and (target.is_file() or any(p.name != ".gitkeep" for p in target.iterdir())):
                external_present += 1
                print(f"[OK]   External {entry['model_id']:32s} present at {rel_path}")
            else:
                external_missing += 1
                tag = "[WARN]" if args.bundled_only or not entry["required"] else "[MISS]"
                print(f"{tag} External {entry['model_id']:32s} not yet downloaded ({entry['download_method']})")

    print(
        f"\nSummary: bundled_ok={bundled_ok}, external_present={external_present}, "
        f"external_missing={external_missing}, failures={failures}"
    )
    return 1 if failures > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
