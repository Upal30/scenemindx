"""
Phase 5 Model Selection, Promotion Gate, Training Status Constants & Baseline Loader.

Enforces Part 12 & Part 13 rules:
  - Valid statuses: TRAINED_WITH_VALID_DATA | INFERENCE_ONLY |
    TRAINING_BLOCKED_NO_VALID_DATA | NEEDS_HUMAN_ANNOTATION | NOT_EVALUATED
  - Never promotes a candidate over the previous ACTIVE model unless all 5 gates pass:
      1. Valid held-out evaluation protocol
      2. Outperforms appropriate baseline on comparable metrics
      3. Zero source-video leakage
      4. Checkpoint reloads cleanly
      5. Inference interface passes tests
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

import os
ORIGINAL_REPORTS_DIR = (
    Path(os.environ.get("SCENEMINDX_REPORTS_DIR", str(Path(__file__).resolve().parents[4] / "data" / "reports")))
)


class Phase5TrainingStatus(str, Enum):
    TRAINED_WITH_VALID_DATA = "TRAINED_WITH_VALID_DATA"
    INFERENCE_ONLY = "INFERENCE_ONLY"
    TRAINING_BLOCKED_NO_VALID_DATA = "TRAINING_BLOCKED_NO_VALID_DATA"
    NEEDS_HUMAN_ANNOTATION = "NEEDS_HUMAN_ANNOTATION"
    NOT_EVALUATED = "NOT_EVALUATED"


def evaluate_model_promotion(
    feature_id: str,
    previous_active_model: str,
    candidate_name: str,
    valid_eval_protocol: bool,
    outperforms_baseline: bool,
    no_leakage: bool,
    checkpoint_reloads: bool,
    inference_tests_pass: bool,
) -> Dict[str, Any]:
    """Strict 5-gate model promotion decision (retains previous ACTIVE if any gate fails)."""
    gates = {
        "1_valid_evaluation_protocol": valid_eval_protocol,
        "2_outperforms_baseline": outperforms_baseline,
        "3_no_leakage_detected": no_leakage,
        "4_checkpoint_reloads_correctly": checkpoint_reloads,
        "5_inference_tests_pass": inference_tests_pass,
    }
    promoted = all(gates.values())
    return {
        "feature_id": feature_id,
        "candidate_model": candidate_name,
        "previous_active_model": previous_active_model,
        "active_model_decision": candidate_name if promoted else previous_active_model,
        "promoted": promoted,
        "gates": gates,
        "reason": (
            "All 5 promotion criteria satisfied."
            if promoted
            else f"Retained {previous_active_model} as ACTIVE: "
            + ", ".join(k for k, v in gates.items() if not v)
            + " not satisfied."
        ),
    }


def load_baseline_summary(feature_id: str) -> Dict[str, Any]:
    """Load untouched V7/V8/V10 baseline metrics for Features 01, 02, 03, 06, 07, 08, 10."""
    fid = str(feature_id).zfill(2)
    rep_map = {
        "01": ORIGINAL_REPORTS_DIR / "V8" / "feature_01_automatic_event_timeline_report.json",
        "02": ORIGINAL_REPORTS_DIR / "V8" / "feature_02_multi_event_reasoning_report.json",
        "03": ORIGINAL_REPORTS_DIR / "V8" / "feature_03_event_sequence_analysis_report.json",
        "06": ORIGINAL_REPORTS_DIR / "V8" / "feature_06_event_to_object_relationship_report.json",
        "07": ORIGINAL_REPORTS_DIR / "V10" / "F07_V10_REPORT.json",
        "08": ORIGINAL_REPORTS_DIR / "V8" / "feature_08_event_replay_report.json",
        "10": ORIGINAL_REPORTS_DIR / "V10" / "F10_V10_REPORT.json",
    }
    path = rep_map[fid]
    data = json.loads(path.read_text(encoding="utf-8"))
    if fid == "07":
        t = data.get("test", {})
        return {
            "baseline_model": "feature_07_event_chain_analysis_v10.pt",
            "source_report": str(path),
            "queries": t.get("queries"),
            "recall_at_1": t.get("recall_at_1"),
            "mrr": t.get("mrr_stable_ties"),
            "macro_f1": t.get("macro_f1"),
            "accuracy": t.get("accuracy"),
        }
    if fid == "10":
        t = data.get("test_metrics", {}).get("v10_hypothesis_conditioned", {})
        j = data.get("joint_predicted_hypothesis_evaluation", {})
        return {
            "baseline_model": "feature_10_hdeap_human_evidence_v10.pt",
            "source_report": str(path),
            "queries": t.get("queries"),
            "mIoU_top1": t.get("mIoU_top1"),
            "R1_IoU50": t.get("R1_IoU50"),
            "R3_IoU50": t.get("R3_IoU50"),
            "joint_answer_and_evidence_IoU50": j.get("joint_answer_and_evidence_IoU50"),
        }
    if fid == "03":
        return {
            "baseline_model": "feature_03_event_sequence_analysis_v7.pt",
            "source_report": str(path),
            "status": data.get("status"),
            "claim_limit": data.get("claim_limit"),
        }
    t = data.get("v8_metrics", {}).get("test", {})
    r = t.get("ranking", {})
    return {
        "baseline_model": Path(data.get("active_checkpoint", f"feature_{fid}_v8.pt")).name,
        "source_report": str(path),
        "status": data.get("status"),
        "samples": t.get("samples"),
        "accuracy": t.get("accuracy"),
        "macro_f1": t.get("macro_f1"),
        "recall_at_1": r.get("recall_at_1"),
        "mrr": r.get("mean_reciprocal_rank"),
        "claim_limit": data.get("claim_limit"),
    }
