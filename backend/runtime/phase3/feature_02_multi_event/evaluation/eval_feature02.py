"""
Feature 02 — Multi-Event Reasoning Evaluation Metrics & Baseline Comparison.

Computes:
  - Multi-event Macro-F1 & per-relation Precision/Recall/F1
  - Event pair accuracy
  - Source-video group-disjoint bootstrap 95% confidence intervals
  - Comparison against untouched V8 Feature 02 baseline report
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

from phase3.feature_02_multi_event.models.multi_event_model import RELATION_LABELS


def compute_multiclass_macro_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = RELATION_LABELS,
) -> Dict[str, Any]:
    if not y_true or len(y_true) != len(y_pred):
        return {"accuracy": 0.0, "macro_f1": 0.0, "per_class": {}, "samples": 0}
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc = correct / len(y_true)
    per_class: Dict[str, Dict[str, float]] = {}
    f1_vals: List[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        sup = tp + fn
        if sup == 0 and fp == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sup,
        }
        if sup > 0:
            f1_vals.append(f1)
    macro_f1 = sum(f1_vals) / len(f1_vals) if f1_vals else 0.0
    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "per_class": per_class,
        "samples": len(y_true),
    }


def load_v8_feature02_baseline(original_reports_dir: Path) -> Dict[str, Any]:
    path = original_reports_dir / "V8" / "feature_02_multi_event_reasoning_report.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    t = data.get("v8_metrics", {}).get("test", {})
    return {
        "baseline_version": "V8_Feature02",
        "source_report": str(path),
        "status": data.get("status"),
        "method": data.get("v8_method"),
        "samples": t.get("samples"),
        "accuracy": t.get("accuracy"),
        "macro_f1": t.get("macro_f1"),
        "balanced_accuracy": t.get("balanced_accuracy"),
        "claim_limit": data.get("claim_limit"),
    }
