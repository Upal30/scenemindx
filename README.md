# SceneMindX

> **A Modular, Evidence-Grounded Video Intelligence and Hypothesis-Driven Investigation Platform.**

SceneMindX is a research-oriented, full-stack video intelligence platform combining shared visual perception, temporal reasoning, multi-object tracking, structured event-object graphs, hypothesis-driven evidence acquisition (HDEAP), partial AI manipulation attribution (MARS), lightweight temporal Evidence-RAG (F13), and an independent bilingual (English & Bengali) grounded Explanation Engine—engineered to execute sequentially within an **8 GB VRAM** single-GPU budget.

---

## System Architecture

```text
Video Upload (.mp4/.avi/.mov/.mkv/.webm, <=500 MiB)
   │
   ▼
SharedVideoEngine + QualityControlledPerceptionEngine (Sequential 8 GB VRAM)
   ├── CLIP ViT-B/32 + R3D-18 (16-bin & 8-bin visual/motion features)
   ├── SSDLite320 MobileNetV3 COCO + Inference-Time Detection QC (native-pixel boxes)
   ├── RefinedByteStyleTracker + OSNet-AIN (CPU) + 5-Metric Person Differentiation
   ├── R3D-18 Kinetics-400 (0.55 OOV confidence gate) + BLIP-base Frame Captioner
   ▼
UnifiedSceneMindOrchestrator (PreWebHardenedAPI, /api/v1/*)
   ├── Core 12 AI Features (F01–F12) + UnifiedEventObjectGraph + EvidenceFusion
   ├── F13 Evidence-RAG (CPU all-MiniLM-L6-v2 + SQLite + FTS5 + Cosine Retrieval)
   └── Independent Bilingual Explanation Engine (EN / বাংলা, Qwen3-4B / Deterministic)
   ▼
React 19 + TypeScript + Vite Enterprise Dashboard (Portrait & Landscape Adaptive Player)
```

---

## Core 12 Features + F13 Evidence-RAG

| ID | Feature | Active Model / Engine | Status |
|---|---|---|---|
| **F01** | Automatic Event Timeline | `feature_01_automatic_event_timeline_v8.pt` + `RefinedEventTimelineEngine` | Active (uncalibrated boundaries) |
| **F02** | Multi-Event Reasoning | `feature_02_multi_event_reasoning_v8.pt` + `Phase5MultiEventEngine` | Active (TempCompass Platt ECE 0.0534 evaluated, unpromoted candidate) |
| **F03** | Event Sequence Analysis | `feature_03_event_sequence_analysis_v7.pt` + `Phase5EventSequenceEngine` | Active (temporal reversal limitation documented) |
| **F04** | Temporal Relationship Graph | `feature_04_temporal_relationship_graph_v8.pt` + `UnifiedEventObjectGraph` | Active (needs external validation) |
| **F05** | Object-Centric Temporal Memory | `feature_05_object_centric_temporal_memory_v8.pt` + `RefinedByteStyleTracker` + OSNet-AIN | Active (single-camera tracking only) |
| **F06** | Event-to-Object Relationship | `feature_06_event_to_object_relationship_v8.pt` + `Phase5EventObjectEngine` | Active (never auto-verifies interactions) |
| **F07** | Event Chain Analysis & VideoQA | `feature_07_event_chain_analysis_v10.pt` + `feature_07_semantic_causal_videoqa_v10.pt` | Active (ActivityNet Macro-F1 0.7147; NExT-QA 0.5053) |
| **F08** | Event Replay | `feature_08_event_replay_v8.pt` + `Phase5EventReplayEngine` | Active (multi-modal 16-bin + Temporal NMS) |
| **F09** | Interactive Event Graph | `feature_09_interactive_event_graph_v8.pt` + `InteractiveEventGraphHardener` | Active (React Flow editable graph) |
| **F10** | HDEAP Hypothesis Investigation | `feature_10_hdeap_human_evidence_v10.pt` + `feature_10_hdeap_v8.pt` + HDEAP v2/v3 | Active (NExT-GQA Platt ECE 0.0297 @ IoU>=0.30) |
| **F11** | Partial AI Manipulation Detection | `feature_11_partial_ai_manipulation_localizer_v6.onnx` (Vector Institute MARS) | External 758 MB prerequisite (uncalibrated attribution) |
| **F12** | Intelligent Chatbot | `Qwen/Qwen3-1.7B` + `feature_12_chatbot_adapter_fixed` (QLoRA) | Active (4-bit sequential + grounded fallback) |
| **F13** | **Evidence-RAG** (Auxiliary) | CPU `all-MiniLM-L6-v2` + SQLite + FTS5 + Cosine + F12 integration | Active auxiliary retrieval service |

---

## Hardware & GPU Requirements

- **Tested Target Hardware:** NVIDIA RTX 3070 Laptop GPU (**8 GB VRAM**), Python **3.12**, CUDA **12.4**, PyTorch **2.6.0+cu124**, ONNX Runtime GPU **1.22.0**, Node.js **22+ / 26**.
- **Strict Sequential GPU Discipline:** Uvicorn runs with `--workers 1` and a global `_gpu_lock`. Perception encoders, MARS ONNX, Qwen3-1.7B, and Qwen3-4B are never loaded concurrently.
- **CPU Fallback:** Backend API, F13 Evidence-RAG, deterministic explanations, and unit tests run cleanly on CPU-only machines.

---

## Quick Start (Windows)

```powershell
# 1. Clone repository (with Git LFS for the F12 QLoRA safetensors adapter)
git lfs install
git clone https://github.com/Upal30/scenemindx.git
cd scenemindx

# 2. Run automated Windows setup (creates .venv, installs CUDA PyTorch + backend + npm ci)
powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1

# 3. Download official upstream pretrained backbones (CLIP, MiniLM, BLIP, R3D-18, SSDLite320)
#    Add --include-llm if you also want local Qwen3-1.7B & Qwen3-4B-Instruct-2507
.venv\Scripts\python.exe scripts/download_models.py

# 4. Verify bundled checkpoints & manifest integrity
.venv\Scripts\python.exe scripts/verify_models.py

# 5. Start Backend (127.0.0.1:8000) & Frontend (127.0.0.1:5173)
powershell -ExecutionPolicy Bypass -File scripts/run_windows.ps1
```

Linux/macOS scripts are also provided in `scripts/setup.sh` and `scripts/run.sh`.

---

## Model Asset Packaging

- **Included in Git (`models/active_checkpoints/`, `5.78 MB` total):** All 12 active project-owned `.pt` checkpoints (F01–F10 + VideoQA + HDEAP proxy) plus `ACTIVE_MODELS.json`.
- **Included via Git LFS (`models/adapters/feature_12_chatbot_adapter_fixed/`):** Qwen3-1.7B QLoRA adapter (`adapter_model.safetensors`, `66.55 MB`) and tokenizer files.
- **Included in Git (`models/shared_pretrained/`):** `osnet_ain_msmt17.onnx` (`8.34 MB`) and MARS config JSONs (`serving.json`, `usual_ranges.fp16.json`).
- **Official External Downloads (`scripts/download_models.py`):** CLIP ViT-B/32, all-MiniLM-L6-v2, BLIP-base, R3D-18, SSDLite320, Qwen3-1.7B, Qwen3-4B-Instruct-2507.
- **External Deployment Prerequisite:** `feature_11_partial_ai_manipulation_localizer_v6.onnx` (`758.37 MB`, Vector Institute MARS) is excluded from Git due to GitHub's 100 MB file limit; see [models/README.md](models/README.md).

---

## Testing

```powershell
# Backend & model manifest integrity tests (CPU-safe, no large GPU weights required)
.venv\Scripts\python.exe -m pytest -q backend/tests/test_release_api.py

# Frontend TypeScript check & production build
cd frontend
npm run lint
npm run build
```

---

## Documentation

- [Architecture Guide](docs/ARCHITECTURE.md)
- [12 Core Features + F13 Evidence-RAG](docs/FEATURES.md)
- [Model Catalog & Active Checkpoints](docs/MODEL_CATALOG.md)
- [Datasets & Evaluation Benchmarks](docs/DATASETS.md)
- [API Documentation](docs/API_DOCUMENTATION.md)
- [Research Contributions](docs/RESEARCH_CONTRIBUTIONS.md)
- [Deployment & Environment Guide](docs/DEPLOYMENT.md)
- [Known Research Limitations](docs/LIMITATIONS.md)
- [Model Assets & Licensing](models/README.md)

---

## Citation

```bibtex
@software{scenemindx2026,
  title   = {SceneMindX: A Modular, Evidence-Grounded Video Intelligence and Hypothesis-Driven Investigation Platform},
  year    = {2026},
  version = {0.1.0-demo},
  url     = {https://github.com/Upal30/scenemindx}
}
```
