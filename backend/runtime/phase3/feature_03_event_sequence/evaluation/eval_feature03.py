"""
Feature 03 — Event Sequence Analysis Evaluation Metrics & Baseline Comparison.

Evaluates:
  - Pairwise ordering accuracy
  - Temporal relation Macro-F1 (BEFORE / AFTER / OVERLAPS)
  - Sequence consistency score
  - Reversed sequence sensitivity (drop in consistency when event order is reversed)
  - Temporal ordering robustness under boundary jitter
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence

from phase3.feature_02_multi_event.evaluation.eval_feature02 import compute_multiclass_macro_f1
from phase3.feature_03_event_sequence.inference.event_sequence_engine import (
    EventSequenceAnalysisEngine,
)
from phase3.feature_03_event_sequence.models.event_sequence_model import ORDER_LABELS
from phase3.shared_temporal_engine.token_builder import EventRepresentationStore


def evaluate_reversal_sensitivity(
    engine: EventSequenceAnalysisEngine,
    store: EventRepresentationStore,
) -> Dict[str, Any]:
    """Measure consistency score on chronological order vs. reversed order."""
    fwd = engine.analyze_sequence(store)
    rev_indices = list(reversed(range(store.num_events)))
    rev = engine.analyze_sequence(store, custom_order_indices=rev_indices)

    fwd_score = float(fwd["sequence_consistency"]["consistency_score"])
    rev_score = float(rev["sequence_consistency"]["consistency_score"])
    return {
        "forward_consistency": fwd_score,
        "reversed_consistency": rev_score,
        "reversal_sensitivity_delta": round(fwd_score - rev_score, 4),
        "reversed_detected": bool(rev["sequence_consistency"]["is_reversed_sequence"]),
    }


def compute_pairwise_order_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> Dict[str, Any]:
    return compute_multiclass_macro_f1(y_true, y_pred, labels=ORDER_LABELS)


def load_v7_feature03_baseline(original_reports_dir: Path) -> Dict[str, Any]:
    path = original_reports_dir / "V8" / "feature_03_event_sequence_analysis_report.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "baseline_version": "V7_Feature03_Preserved",
        "source_report": str(path),
        "status": data.get("status"),
        "active_checkpoint": data.get("active_checkpoint"),
        "active_sha256": data.get("active_sha256"),
        "claim_limit": data.get("claim_limit"),
        "note": data.get("note"),
    }
