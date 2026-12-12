# Known Research Limitations

SceneMindX is a research prototype (`READY_FOR_WEB_INTEGRATION_WITH_RESEARCH_LIMITATIONS`, `production_ready: false`):

1. **Vocabulary Boundaries of Frozen Pretrained Encoders:**
   - `SSDLite320` is limited to 80 COCO object categories (no `"ATM"`, `"crowbar"`, or domain-specific forensic classes).
   - `R3D-18` is limited to 400 Kinetics-400 human activity classes; low-confidence (`< 0.55`) out-of-vocabulary predictions are gated to `uncertain_action` and logged only in diagnostic metadata.
2. **Temporal Reversal Invariance (F03 & F07):** Frozen 8-bin CLIP + short-clip R3D-18 features exhibited near-chance directional sensitivity on TempCompass reversal tests (`Acc = 0.4878`). Temporal ordering does not prove causality.
3. **Calibration Coverage:** Only F02 (TempCompass `yes_no`, Platt ECE `0.0534`) and F10 (NExT-GQA localization conciseness proxy, Platt ECE `0.0297` @ IoU >= 0.30) have held-out statistical calibration. Scores for F01, F03–F09, and F11 are uncalibrated raw scores.
4. **Human Annotation Pending:** F06 never auto-promotes co-occurrence to `VERIFIED_SEMANTIC_INTERACTION`, and F10 never auto-declares verified contradictions without human-verified contradiction labels.
5. **Single-Camera Tracking Scope (F05):** `RefinedByteStyleTracker` + `OSNet-AIN` provides single-camera short-term tracklet continuity only; cross-camera person re-identification is not supported.
6. **External Validation Pending (F11 MARS):** MARS ONNX attribution scores are uncalibrated and require external manipulation benchmark validation before forensic deployment.
