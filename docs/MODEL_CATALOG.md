# SceneMindX Model Catalog

Authoritative summary derived from `models/manifest.json` and `models/active_checkpoints/ACTIVE_MODELS.json`.

## 1. Active Project-Owned Checkpoints (Bundled in Git — 5.78 MB)

| Feature | Checkpoint | Version | Size | Training / Calibration Status |
|---|---|---|---:|---|
| F01 | `feature_01_automatic_event_timeline_v8.pt` | V8 | 0.08 MB | Proxy trained (ActivityNet), uncalibrated |
| F02 | `feature_02_multi_event_reasoning_v8.pt` | V8 | 0.89 MB | Active V8; TempCompass QA calibrated (Platt ECE 0.0534, candidate unpromoted) |
| F03 | `feature_03_event_sequence_analysis_v7.pt` | V7 | 1.50 MB | Active V7 (ActivityNet Macro-F1 0.6162); reversal-invariant limitation |
| F04 | `feature_04_temporal_relationship_graph_v8.pt` | V8 | 0.06 MB | Needs external validation |
| F05 | `feature_05_object_centric_temporal_memory_v8.pt` | V8 | 0.12 MB | Needs external validation |
| F06 | `feature_06_event_to_object_relationship_v8.pt` | V8 | 0.62 MB | Needs human annotation |
| F07 | `feature_07_event_chain_analysis_v10.pt` | V10 | 0.24 MB | Active V10 (ActivityNet Macro-F1 0.7147) |
| F07 QA | `feature_07_semantic_causal_videoqa_v10.pt` | V10 | 0.94 MB | Active V10 (NExT-QA Acc 0.5053) |
| F08 | `feature_08_event_replay_v8.pt` | V8 | 0.92 MB | Active V8 + Phase 5 multi-modal NMS |
| F09 | `feature_09_interactive_event_graph_v8.pt` | V8 | 0.14 MB | Active V8 + Phase 6.5 structural hardener |
| F10 | `feature_10_hdeap_human_evidence_v10.pt` | V10 | 0.05 MB | Active V10 (NExT-GQA Platt ECE 0.0297 @ IoU>=0.30) |
| F10 Proxy | `feature_10_hdeap_v8.pt` | V8 | 0.22 MB | Active V8 auxiliary proxy ranker |

## 2. Active Fine-Tuned Adapter (Git LFS)

- **F12 QLoRA Adapter:** `models/adapters/feature_12_chatbot_adapter_fixed/` (`adapter_model.safetensors`, `66.55 MB` via Git LFS) for base `Qwen/Qwen3-1.7B`.

## 3. Shared Pretrained Backbones

| Model | License | Delivery | Device |
|---|---|---|---|
| `osnet_ain_msmt17.onnx` | MIT | Bundled in Git (`8.34 MB`) | CPU ONNX |
| `openai/clip-vit-base-patch32` | MIT | `scripts/download_models.py` | CUDA FP16 |
| `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | `scripts/download_models.py` | CPU |
| `Salesforce/blip-image-captioning-base` | BSD-3-Clause | `scripts/download_models.py` | CUDA FP16 |
| `torchvision r3d_18 (KINETICS400_V1)` | BSD-3-Clause | `scripts/download_models.py` | CUDA FP16 |
| `torchvision ssdlite320_mobilenet_v3_large (COCO_V1)` | BSD-3-Clause | `scripts/download_models.py` | CUDA |
| `Qwen/Qwen3-1.7B` | Apache-2.0 | `scripts/download_models.py --include-llm` | CUDA 4-bit |
| `Qwen/Qwen3-4B-Instruct-2507` | Apache-2.0 | `scripts/download_models.py --include-llm` | CUDA 4-bit |
| `feature_11_partial_ai_manipulation_localizer_v6.onnx` (MARS) | Upstream MARS | External deployment prerequisite (`758.37 MB`) | CUDA ONNX |

## 4. Excluded Unpromoted Candidates

Four Phase 6.6 Round 2 adapters were evaluated and **not promoted** (`CANDIDATE_NOT_PROMOTED`) due to task mismatch, reversal invariance, or insufficient margin; they are intentionally omitted from this release.
