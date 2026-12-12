"""
Phase 6 Confidence & Uncertainty Engine.

STRICT RULES:
  - Preserves every individual model's raw confidence separately.
  - NEVER blindly averages unrelated uncalibrated model confidences.
  - NEVER claims statistical calibration unless calibrated on held-out data.
  - Explicitly detects missing predictions, conflicting outputs, and uncertainty reasons.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence
from phase6.schemas.contracts import ConfidenceAssessment, ModelConfidenceEntry


class SceneMindXConfidenceEngine:
    """Honest, uncalibrated-aware confidence & uncertainty assessor."""

    def assess(
        self,
        expected_features: Sequence[str],
        feature_outputs: Dict[str, Any],
        fused_evidence: Dict[str, Any],
    ) -> ConfidenceAssessment:
        entries: List[ModelConfidenceEntry] = []
        missing: List[str] = []
        conflicts: List[str] = []
        reasons: List[str] = []

        for fid in expected_features:
            fid_str = str(fid).zfill(2)
            out = feature_outputs.get(fid_str)
            if out is None or out.get("error"):
                missing.append(fid_str)
                reasons.append(f"Feature {fid_str} output missing or returned an error.")
                continue

            if fid_str == "01" and out.get("timeline"):
                c = max(float(e.get("confidence", 0.0)) for e in out["timeline"])
                entries.append(ModelConfidenceEntry(feature_id="01", model_name="Phase5EventTimeline", raw_confidence=round(c, 4)))
            elif fid_str == "02" and out.get("multi_event_qa"):
                c = float(out["multi_event_qa"].get("confidence", 0.0))
                entries.append(ModelConfidenceEntry(feature_id="02", model_name="Phase5MultiEvent", raw_confidence=round(c, 4)))
            elif fid_str == "03" and out.get("sequence_analysis"):
                c = float(out["sequence_analysis"].get("sequence_consistency", {}).get("consistency_score", 0.0))
                entries.append(ModelConfidenceEntry(feature_id="03", model_name="Phase5EventSequence", raw_confidence=round(c, 4)))
            elif fid_str == "06" and out.get("links"):
                c = max(float(l.get("confidence", 0.0)) for l in out["links"])
                entries.append(ModelConfidenceEntry(feature_id="06", model_name="Phase5EventObject", raw_confidence=round(c, 4)))
            elif fid_str == "07" and out.get("event_chains", {}).get("chains"):
                c = float(out["event_chains"]["chains"][0].get("chain_score", 0.0))
                entries.append(ModelConfidenceEntry(feature_id="07", model_name="Phase5EventChain", raw_confidence=round(c, 4)))
            elif fid_str == "08" and out.get("retrieved_moments"):
                raw = float(out["retrieved_moments"][0].get("combined_score", 0.0))
                c = max(0.0, min(1.0, 0.5 + raw))
                entries.append(ModelConfidenceEntry(feature_id="08", model_name="Phase5EventReplay", raw_confidence=round(c, 4)))
            elif fid_str == "10":
                c = float(out.get("confidence", 0.0))
                entries.append(ModelConfidenceEntry(feature_id="10", model_name="Phase5HDEAPv3", raw_confidence=round(c, 4)))
            elif fid_str == "11" and out.get("video_fake_probability") is not None:
                c = float(out["video_fake_probability"])
                entries.append(
                    ModelConfidenceEntry(
                        feature_id="11",
                        model_name="MARS_v6_ONNX",
                        raw_confidence=round(c, 4),
                        calibration_note="Raw MARS fake probability (forensic indicator only, not proof).",
                    )
                )

        if fused_evidence.get("potential_counter_signals"):
            conflicts.append("Potential counter-evidence signals detected alongside supporting items.")
            reasons.append("Conflicting evidence requires human verification.")
        if fused_evidence.get("fusion_status") == "INSUFFICIENT_EVIDENCE":
            reasons.append("Insufficient supporting evidence across executed features.")
        if not entries:
            reasons.append("No numeric feature confidence signals were available.")

        completeness = (
            (len(expected_features) - len(missing)) / max(1, len(expected_features))
            if expected_features
            else 0.0
        )

        if missing or conflicts or fused_evidence.get("fusion_status") == "INSUFFICIENT_EVIDENCE":
            band = "LOW"
        elif completeness >= 0.85 and len(fused_evidence.get("supporting_evidence", [])) >= 2:
            band = "HIGH_REQUIRES_VERIFICATION"
        else:
            band = "MODERATE"

        reasons.append("Model confidences are uncalibrated pretrained/heuristic scores.")

        return ConfidenceAssessment(
            model_confidences=entries,
            evidence_completeness=round(float(completeness), 4),
            missing_features=missing,
            conflicting_signals=conflicts,
            uncertainty_reasons=reasons,
            overall_reliability_band=band,
            is_statistically_calibrated=False,
        )
