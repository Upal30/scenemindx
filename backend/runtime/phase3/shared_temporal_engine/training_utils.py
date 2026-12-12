"""
Shared Training Utilities for Phase 3 Features 02, 03, and 07.

Implements:
  - Strict source-video group-disjoint train/validation/test splitting
  - Hard negative sampling helpers
  - Class-balanced loss weight computation
  - Early stopping & best-validation checkpoint manager (never selects on test set!)
  - Versioned checkpoint save/load with explicit training provenance flags
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


TRAINING_BLOCKED_STATUS = "TRAINING_BLOCKED_NO_VALID_DATA"


@dataclass
class TrainingConfig:
    """Standard Phase 3 training hyperparameters."""

    epochs: int = 30
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 6
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    seed: int = 42
    hard_negative_ratio: float = 0.5


def assign_group_disjoint_splits(
    video_ids: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: str = "scenemindx_phase3",
) -> Dict[str, str]:
    """Deterministically map unique source video IDs to train/val/test with zero leakage."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    unique = sorted(set(str(v) for v in video_ids))
    ranked = sorted(
        unique,
        key=lambda vid: hashlib.sha256(f"{seed}::{vid}".encode("utf-8")).hexdigest(),
    )
    n = len(ranked)
    mapping: Dict[str, str] = {}
    if n == 0:
        return mapping
    if n == 1:
        mapping[ranked[0]] = "test"
    elif n == 2:
        mapping[ranked[0]] = "train"
        mapping[ranked[1]] = "test"
    else:
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        for idx, vid in enumerate(ranked):
            if idx < n_train:
                mapping[vid] = "train"
            elif idx < n_train + n_val:
                mapping[vid] = "validation"
            else:
                mapping[vid] = "test"
    return mapping


def verify_disjoint_video_splits(
    train_videos: Iterable[str],
    val_videos: Iterable[str],
    test_videos: Iterable[str],
) -> None:
    """Raise ValueError if any source video appears in more than one split."""
    tr = set(train_videos)
    va = set(val_videos)
    te = set(test_videos)
    overlap = (tr & va) | (tr & te) | (va & te)
    if overlap:
        raise ValueError(f"Source-video split leakage detected across splits: {sorted(overlap)}")


def compute_class_balanced_weights(
    labels: Sequence[int],
    num_classes: int,
) -> torch.Tensor:
    """Inverse-frequency class weights normalized to mean 1.0."""
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for lbl in labels:
        if 0 <= int(lbl) < num_classes:
            counts[int(lbl)] += 1.0
    weights = torch.where(counts > 0, counts.sum() / (num_classes * counts.clamp(min=1.0)), torch.ones_like(counts))
    return weights / weights.mean().clamp(min=1e-6)


class EarlyStoppingTracker:
    """Tracks validation metric only (never test set!) for early stopping & checkpointing."""

    def __init__(self, patience: int = 6, higher_is_better: bool = True) -> None:
        self.patience = patience
        self.higher_is_better = higher_is_better
        self.best_score: Optional[float] = None
        self.best_epoch: int = -1
        self.bad_epochs: int = 0

    def step(self, score: float, epoch: int) -> Tuple[bool, bool]:
        """Returns (is_new_best, should_stop)."""
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            self.bad_epochs = 0
            return True, False
        improved = (score > self.best_score + 1e-6) if self.higher_is_better else (score < self.best_score - 1e-6)
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.bad_epochs = 0
            return True, False
        self.bad_epochs += 1
        return False, self.bad_epochs >= self.patience


def save_versioned_checkpoint(
    model: nn.Module,
    save_path: str | Path,
    feature_name: str,
    version: str,
    is_trained: bool,
    training_status: str,
    config: Dict[str, Any],
    metrics: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a versioned Phase 3 checkpoint with explicit provenance metadata."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "feature_name": feature_name,
        "version": version,
        "is_trained": bool(is_trained),
        "training_status": training_status,
        "config": config,
        "metrics": metrics or {},
        "state_dict": model.state_dict(),
    }
    torch.save(payload, out)
    return out


def load_versioned_checkpoint(
    model: nn.Module,
    ckpt_path: str | Path,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    """Load a versioned Phase 3 checkpoint and return its metadata (excluding raw state_dict)."""
    payload = torch.load(Path(ckpt_path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    return {k: v for k, v in payload.items() if k != "state_dict"}
