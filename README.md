<p align="center">
  <img src="assets/repository-showcase/hero-banner.svg" alt="SceneMindX — Evidence-Grounded Modular Video Intelligence" width="100%" />
</p>

<p align="center">
  <a href="https://upal30.github.io/scenemindx-demo/"><img src="https://img.shields.io/badge/Live%20Public%20Demo-GitHub%20Pages-00C8FF?style=for-the-badge&logo=githubpages&logoColor=07111F" alt="Public Interactive Demo" /></a>
  <a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/Architecture-8GB%20VRAM%20Sequential-2585FF?style=for-the-badge" alt="Architecture" /></a>
  <a href="docs/FEATURES.md"><img src="https://img.shields.io/badge/Capabilities-12%20Core%20%2B%20F13%20RAG-A855F7?style=for-the-badge" alt="Capabilities" /></a>
  <a href="#research-performance-and-results"><img src="https://img.shields.io/badge/Evaluation-Audit%20Verified-10B981?style=for-the-badge" alt="Research Results" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=for-the-badge" alt="License" /></a>
</p>

<p align="center">
  <a href="#project-overview">Overview</a> &nbsp;·&nbsp;
  <a href="#application-screenshots">Screenshots</a> &nbsp;·&nbsp;
  <a href="#the-13-capabilities">13 Capabilities</a> &nbsp;·&nbsp;
  <a href="#system-architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#research-performance-and-results">Results</a> &nbsp;·&nbsp;
  <a href="#datasets">Datasets</a> &nbsp;·&nbsp;
  <a href="#models-and-algorithms">Models</a> &nbsp;·&nbsp;
  <a href="https://upal30.github.io/scenemindx-demo/">Interactive Demo</a> &nbsp;·&nbsp;
  <a href="docs/DEPLOYMENT.md">Deployment</a>
</p>

---

## Project Description

**SceneMindX** is a modular, evidence-grounded video intelligence and hypothesis-driven investigation platform developed at the **Department of Computer Science and Engineering, East Delta University**. Rather than treating video understanding as isolated frame classification or ungrounded captioning, SceneMindX unifies temporal video understanding, object-centric memory, multi-event relationship reasoning, interactive scene graphs, hypothesis-driven evidence acquisition (**HDEAP**), bilingual (English and Bengali) structured explanations, and lightweight persistent hybrid evidence retrieval (**F13 Evidence-RAG**) under a strict single-GPU **8 GB VRAM** sequential execution architecture.

---

## Project Overview

| Dimension | Summary |
|---|---|
| **Research Motivation** | Conventional video pipelines produce disconnected predictions (classification scores, bounding boxes, or captions) without cross-feature provenance, temporal consistency, or explicit uncertainty control. |
| **Core Problem** | How to coordinate specialized visual, temporal, tracking, relational, forensic, and language models on consumer-grade hardware while preserving verifiable timestamps and preventing hallucinated causal or interaction claims. |
| **Proposed Approach** | A single-pass shared representation bus feeding 12 core modular video intelligence features (`F01–F12`), an evidence-fusion and graph-hardening orchestrator, conservative epistemic safeguards, and an auxiliary CPU Evidence-RAG service (`F13`). |
| **System Objective** | Provide an auditable, interactive video investigation workstation where every timeline proposal, object track, graph edge, hypothesis candidate, and bilingual explanation traces back to its exact video interval and model provenance. |

---

## Application Screenshots

> The screenshots below are captured from the actual SceneMindX Phase 7 web application.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/repository-showcase/dashboard-overview.jpg" alt="SceneMindX Intelligence Command Center and Video Analysis Workstation" width="100%" />
      <p align="center"><strong>Intelligence Command Center &amp; Video Analysis Workstation</strong><br/><sub>Top KPI strip (event proposals, tracked objects, unique person track IDs, event relationships, evidence candidates), adaptive video player, synchronized event timeline, and bilingual AI Explanation Engine sidebar.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/repository-showcase/analytical-panels-overview.jpg" alt="SceneMindX Analytical Panels: Timeline, Object Tracking, Scene Graph, and Evidence Review" width="100%" />
      <p align="center"><strong>Synchronized Analytical Panels (F01, F04/F05, F09, HITL Review)</strong><br/><sub>Automatic Event Timeline (F01), single-camera Object Tracking (F04/F05), Interactive Scene Graph (F09), and human-in-the-loop Evidence Review queue.</sub></p>
    </td>
  </tr>
</table>

<!-- Additional feature-specific screenshots (event-timeline.png, object-tracking.png, interactive-event-graph.png, hdeap-investigation.png, explanation-engine.png, evidence-rag.png) can be added to assets/repository-showcase/ as they are captured. -->

---

## The 13 Capabilities

SceneMindX comprises **12 original core AI features (`F01–F12`)** plus **1 auxiliary retrieval capability (`F13 Evidence-RAG`)** added to index and query structured analysis outputs. `F13` is a lightweight retrieval-augmented generation service—**not** a newly trained vision model.

### Original Core Features (`F01–F12`)

| ID | Feature | Primary Capability & Active Runtime |
|---|---|---|
| **F01** | **Automatic Event Timeline** | Multimodal CLIP + R3D-18 change-point localization, Temporal NMS, native-grounded object lists, and 0.55 OOV action gating (`feature_01_automatic_event_timeline_v8.pt` + `RefinedEventTimelineEngine`). |
| **F02** | **Multi-Event Reasoning** | Pairwise temporal and semantic relation classification (`BEFORE`, `AFTER`, `OVERLAPS`, `CO_OCCURS`, `INTERACTS`, `UNKNOWN`) (`feature_02_multi_event_reasoning_v8.pt` + `Phase5MultiEventEngine`). |
| **F03** | **Event Sequence Analysis** | Chronological event ordering, sequence consistency scoring, transition analysis, and reversal sensitivity auditing (`feature_03_event_sequence_analysis_v7.pt` + `Phase5EventSequenceEngine`). |
| **F04** | **Temporal Relationship Graph** | Structured event-object temporal graph construction linking intervals, tracks, and relational edges (`feature_04_temporal_relationship_graph_v8.pt` + `UnifiedEventObjectGraph`). |
| **F05** | **Object-Centric Temporal Memory** | SSDLite320 detection QC, `RefinedByteStyleTracker`, CPU OSNet-AIN appearance re-association, and 5-metric person-count differentiation (`feature_05_object_centric_temporal_memory_v8.pt`). |
| **F06** | **Event-to-Object Relationship** | Conservative 4-level grounding (`PRESENT_DURING_EVENT`, `SPATIALLY_ASSOCIATED`, `INTERACTION_CANDIDATE`; never auto-promotes to `VERIFIED_SEMANTIC_INTERACTION`) (`feature_06_event_to_object_relationship_v8.pt`). |
| **F07** | **Event Chain Analysis &amp; VideoQA** | Multi-step event chain successor ranking (`feature_07_event_chain_analysis_v10.pt`) and semantic causal VideoQA (`feature_07_semantic_causal_videoqa_v10.pt`). |
| **F08** | **Event Replay** | Natural-language moment retrieval across 16-bin CLIP/R3D/BLIP features with duration penalty and Temporal NMS (`feature_08_event_replay_v8.pt`). |
| **F09** | **Interactive Event Graph** | Editable React Flow graph with structural validation, duplicate detection, and timestamp bounds repair (`feature_09_interactive_event_graph_v8.pt` + `InteractiveEventGraphHardener`). |
| **F10** | **HDEAP** | Hypothesis-Driven Evidence Acquisition and Analysis Pipeline with duration-aware ranking, temporal diversity, and contradiction safeguards (`feature_10_hdeap_human_evidence_v10.pt` + `feature_10_hdeap_v8.pt`). |
| **F11** | **Partial AI Manipulation Detection** | Vector Institute MARS ONNX attribution preserving `video_fake_probability`, `frame_contributions`, and `patch_contrib` (strictly isolated from semantic evidence; external 758 MB deployment prerequisite). |
| **F12** | **Intelligent Chatbot** | Grounded conversational assistant powered by `Qwen/Qwen3-1.7B` + fine-tuned QLoRA adapter (`feature_12_chatbot_adapter_fixed`) and independent bilingual (`EN`/`বাংলা`) `Qwen3-4B` / deterministic Explanation Engine. |

### Auxiliary Retrieval Capability (`F13`)

| ID | Service | Architecture &amp; Scope |
|---|---|---|
| **F13** | **Evidence-RAG** *(Auxiliary Service)* | Persistent hybrid retrieval over structured F01–F11 outputs using CPU `all-MiniLM-L6-v2` cosine embeddings + SQLite FTS5/BM25, keeping F11 forensic records isolated by default and integrating sequentially with F12. |

---

## System Architecture

<p align="center">
  <img src="assets/repository-showcase/system-architecture.svg" alt="SceneMindX System Architecture Diagram" width="100%" />
</p>

Detailed component specifications and security hardening controls are documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md).

---

## Research Contributions

SceneMindX distinguishes its **proposed research contributions** from **established pretrained backbones and engineering integration**:

1. **Unified Modular Video Intelligence Architecture:** Coordinates 12 task-specific feature heads and multi-foundation encoders sequentially within a single 8 GB VRAM budget via a shared representation bus.
2. **Shared Timestamped Representation &amp; Provenance:** Preserves exact container timestamps, native bounding-box coordinate scaling, and per-feature provenance envelopes across all downstream reasoning stages.
3. **Event-Object Temporal Relationship Graph:** Integrates event intervals, object tracklets, and relational edges into an auditable, interactive graph with structural consistency checking.
4. **Hypothesis-Driven Evidence Acquisition (HDEAP):** Introduces duration-penalized, NMS-diversified multi-scale evidence ranking with held-out Platt calibration and strict contradiction safeguards.
5. **Conservative Event-Object &amp; Detection Grounding:** Enforces class-aware detection QC, cross-class duplicate-anchor suppression, 5-metric person-count differentiation, and explicit `UNVERIFIED` states without auto-claiming semantic interactions.
6. **Bilingual Structured Explanation:** Generates evidence-referenced English and Bengali explanations with claim verification and uncertainty disclosure.
7. **F13 Persistent Hybrid Evidence Retrieval:** Adds lightweight SQLite + FTS5 + CPU MiniLM retrieval across completed multi-feature analyses without introducing extra GPU memory pressure.

---

## Research Performance and Results

All metrics below are taken directly from the authoritative audit (`SCENEMINDX_MODEL_PERFORMANCE_AND_EVALUATION_AUDIT`). Metrics come from **separate task-specific evaluation protocols** and are not presented as a single shared benchmark.

### A. Active Model Performance

| Feature | Active Version | Evaluation Dataset &amp; Task | Accuracy | Macro-F1 | Additional Reported Metric |
|---|---|---|---:|---:|---|
| **F01** | V8 | ActivityNet Captions (event boundary/moment proxy) | 76.19% | 72.75% | Uncalibrated proposal scores |
| **F02** | V8 | ActivityNet Captions (multi-event relation proxy) | 59.45% | 58.07% | TempCompass QA candidate calibrated (unpromoted) |
| **F03** | V7 | ActivityNet Captions (event-start triple ordering) | 61.88% | 61.62% | Reversal invariance noted on frozen 8-bin features |
| **F04** | V8 | MOT17 / SDD (2 held-out tracking groups) | 91.56% | 91.54% | Needs broader external validation |
| **F05** | V8 | MOT17 / SDD (2 held-out tracking groups) | 87.50% | 87.50% | Single-camera short-term tracking only |
| **F06** | V8 | Event-to-object association proxy | 69.70% | 69.59% | Requires human interaction labels |
| **F07 (Chain)** | V10 | ActivityNet Captions (event successor chain) | — | **71.47%** | Baseline Macro-F1: 70.89% (small margin) |
| **F07 (VideoQA)** | V10 | NExT-QA (multiple-choice VideoQA) | **50.53%** | — | Reversed-order Acc: 50.46% |
| **F08** | V8 | ActivityNet Captions (moment replay proxy) | — | **62.80%** | Multi-modal 16-bin + Temporal NMS |
| **F09** | V8 | Synthetic graph perturbation audit | — | **91.92%** | Real user-edited graph validation pending |
| **F10 (HDEAP)** | V10 | NExT-GQA (human-evidence localization) | — | — | **mIoU@1: 23.35%** |

### B. Previous Baseline vs. Updated Active Models

<p align="center">
  <img src="assets/repository-showcase/baseline-vs-updated-chart.svg" alt="Previous Baseline vs Updated Active Model Comparison" width="100%" />
</p>

| Feature &amp; Metric | Dataset &amp; Task | Previous Model | Updated Active Model | Delta |
|---|---|---:|---:|---:|
| **F02 Macro-F1** | ActivityNet Captions (multi-event relation) | 47.02% | **58.07%** | +11.05% |
| **F06 Macro-F1** | Event-to-object association proxy | 67.58% | **69.59%** | +2.01% |
| **F07 Event Chain Macro-F1** | ActivityNet Captions (event chain) | 59.99% | **71.47%** | +11.48% |
| **F07 VideoQA Accuracy** | NExT-QA (VideoQA) | 40.30% | **50.53%** | +10.23% |
| **F08 Event Replay Macro-F1** | ActivityNet Captions (moment retrieval) | 55.12% | **62.80%** | +7.68% |

### C. Feature 10 (HDEAP) Localization &amp; Conciseness Trade-Off

<p align="center">
  <img src="assets/repository-showcase/hdeap-tradeoff-chart.svg" alt="HDEAP Original vs Enhanced Tradeoff Chart" width="100%" />
</p>

| HDEAP Metric (NExT-GQA Held-Out) | Original V10 | Enhanced HDEAP | Effect &amp; Interpretation |
|---|---:|---:|---|
| **Recall@1 (IoU ≥ 0.30)** | 27.25% | **31.34%** | +4.09% improved top-1 coarse localization |
| **Recall@1 (IoU ≥ 0.50)** | 12.38% | **13.57%** | +1.19% improved top-1 strict localization |
| **Recall@3 (IoU ≥ 0.50)** | **29.24%** | 15.17% | Decreased due to strict Temporal NMS removing overlapping top-3 spans |
| **Top-1 mIoU** | **23.35%** | 20.33% | -3.02% trade-off from tighter duration-penalized spans |
| **Evidence Coverage Ratio** | 92.98% | **34.64%** | -58.34% reduction in redundant full-video coverage |

> **Why this trade-off occurs:** Original V10 achieved higher Recall@3 and mIoU partly by returning overly broad evidence windows covering `92.98%` of the video. Adding a **Duration Penalty** and **Temporal NMS** dramatically improved evidence conciseness (`34.64%` coverage) and Top-1 Recall, at the transparently reported cost of lower Recall@3 and slightly lower Top-1 mIoU.

### D. Statistical Confidence Calibration

<p align="center">
  <img src="assets/repository-showcase/calibration-ece-chart.svg" alt="Held-Out Statistical Confidence Calibration Chart" width="100%" />
</p>

| Calibration Scope | Metric | Uncalibrated | Platt Calibrated | Calibration Type |
|---|---|---:|---:|---|
| **HDEAP (NExT-GQA, IoU ≥ 0.30)** | Expected Calibration Error (ECE) | 0.1309 | **0.0297** | Proxy-score calibration (video-disjoint 90/90 split) |
| **HDEAP (NExT-GQA)** | Expected Calibration Error (ECE) | 0.1767 | **0.0438** | Raw-logit calibration |
| **HDEAP (NExT-GQA)** | Brier Score | 0.1461 | **0.0932** | Held-out probabilistic reliability |
| **F02 Candidate (TempCompass)** | Expected Calibration Error (ECE) | 0.0407 | **0.0258** | Candidate-only calibration (adapter unpromoted) |

---

## Datasets

No private surveillance recordings or copyrighted raw datasets are stored in this repository.

| Dataset | Role in SceneMindX | Usage Status |
|---|---|---|
| **ActivityNet Captions** | F01, F02, F03, F07 (Chain), F08 proxy training &amp; evaluation | Trained / Evaluated (V7–V10) |
| **MOT17 &amp; Stanford Drone Dataset (SDD)** | F04, F05 tracking &amp; temporal memory evaluation | Evaluated (2 held-out groups; external validation needed) |
| **NExT-QA** | F07 Semantic Causal VideoQA | Trained / Evaluated (V10 Acc 50.53%) |
| **NExT-GQA** | F10 HDEAP human-evidence localization &amp; held-out calibration | Trained / Calibrated (180 source videos, 90/90 split) |
| **TempCompass** | Phase 6.6 F02 QA calibration, F03 reversal audit, 101-item HITL queue | Audited / Calibrated (candidates unpromoted) |
| **UCF-101 Subset** | Phase 6.6 F01 candidate experiment | Audited (unpromoted due to task mismatch) |
| **MVBench &amp; WILDTRACK** | Dataset inventory &amp; future multi-camera / temporal validation targets | Future Validation Inventory |

See [docs/DATASETS.md](docs/DATASETS.md) for licenses and official sources.

---

## Models and Algorithms

### Frozen Pretrained Foundation Models (Inference Encoders)

- **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`) — Visual-semantic bin &amp; query encoding.
- **R3D-18** (`torchvision.models.video.r3d_18`, `KINETICS400_V1`) — Spatio-temporal motion features &amp; gated action recognition.
- **all-MiniLM-L6-v2** (`sentence-transformers/all-MiniLM-L6-v2`) — Shared semantic text embeddings &amp; CPU F13 Evidence-RAG vectors.
- **SSDLite320 MobileNetV3-Large** (`COCO_V1`) — Object detection with inference-time QC.
- **OSNet-AIN** (`osnet_ain_msmt17.onnx`) — Person-specific appearance embeddings (CPU ONNX).
- **BLIP-base** (`Salesforce/blip-image-captioning-base`) — Frame-level visual captioning.
- **MARS** (`feature_11_partial_ai_manipulation_localizer_v6.onnx`) — Partial AI manipulation attribution (external 758 MB prerequisite).
- **Qwen3-1.7B** (`Qwen/Qwen3-1.7B`) — Base LLM for F12 QLoRA adapter (4-bit sequential).

### SceneMindX Task-Specific Models &amp; ML/DL Methods

- **Trained Active Heads (`models/active_checkpoints/`):** CatBoost, Multi-Layer Perceptrons (MLP), Temporal Transformers, RankNet, linear &amp; hybrid neural/tree fusion scorers (`V7/V8/V10`, 12 bundled `.pt` files totaling `5.78 MB`).
- **Fine-Tuned Adapter (`models/adapters/`):** QLoRA adapter for `Qwen3-1.7B` (`feature_12_chatbot_adapter_fixed`, tracked via Git LFS).
- **Excluded Candidates:** Four unpromoted Phase 6.6 Round 2 adapters (`CANDIDATE_NOT_PROMOTED`) are intentionally excluded.

See [docs/MODEL_CATALOG.md](docs/MODEL_CATALOG.md) and [models/README.md](models/README.md) for SHA256 verification and official download instructions.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 19, TypeScript, Vite, Tailwind CSS, Framer Motion, React Flow (`@xyflow/react`), Recharts |
| **Backend &amp; API** | Python 3.12, FastAPI, Uvicorn (`--workers 1`), Pydantic v2, SQLite + FTS5 |
| **ML &amp; Inference** | PyTorch (CUDA 12.4), Torchvision, HuggingFace Transformers, PEFT, BitsAndBytes, CatBoost, ONNX Runtime, OpenCV, NumPy |
| **CI &amp; Packaging** | GitHub Actions (`backend-checks`, `frontend-checks`), Git LFS, PowerShell &amp; Bash setup scripts |

---

## Public Demonstration

Explore the interactive static demonstration hosted on GitHub Pages (replaying real precomputed SceneMindX pipeline outputs with zero login or backend required):

- **Live Public Website:** **https://upal30.github.io/scenemindx-demo/**
- **Public Demo Repository:** https://github.com/Upal30/scenemindx-demo

> The full local setup and startup instructions for running the live FastAPI + GPU backend are documented in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## Research Limitations and Future Directions

- **Vocabulary &amp; Domain Scope:** Pretrained `SSDLite320` (80 COCO classes) and `R3D-18` (400 Kinetics-400 classes) do not cover specialized surveillance or forensic categories; low-confidence OOV actions (`< 0.55`) are explicitly gated to `uncertain_action`.
- **Temporal Directionality:** Frozen 8-bin CLIP + short-clip R3D-18 features exhibit near-chance temporal reversal sensitivity on F03/F07; future work will evaluate dense directional video transformers (e.g., VideoMAE) and optical-flow cues.
- **Calibration &amp; Human Verification:** Statistical calibration currently covers F02 (candidate) and F10 (NExT-GQA proxy); human-verified interaction (F06) and contradiction (F10) annotations remain ongoing research prerequisites.
- **Single-Camera Tracking &amp; Forensics:** F05 operates within single-camera short-term tracklet continuity (not cross-camera ReID), and F11 MARS requires external benchmark validation before operational forensic use.

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for complete scientific disclosures.

---

## References

1. Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* ICML.
2. Tran, D., et al. (2018). *A Closer Look at Spatiotemporal Convolutions for Action Recognition (R3D-18).* CVPR.
3. Li, J., et al. (2022). *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.* ICML.
4. Zhou, K., et al. (2019). *Omni-Scale Feature Learning for Person Re-Identification (OSNet).* ICCV.
5. Zhang, Y., et al. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV.
6. Krishna, R., et al. (2017). *Dense-Captioning Events in Videos (ActivityNet Captions).* ICCV.
7. Xiao, J., et al. (2021). *NExT-QA: Next Phase of Question-Answering to Explaining Temporal Actions.* CVPR.
8. Xiao, J., et al. (2024). *Can I Trust Your Answer? Visually Grounded Video Question Answering (NExT-GQA).* CVPR.
9. Liu, Y., et al. (2024). *TempCompass: Do Video LLMs Really Understand Videos?* ACL Findings.
10. Qwen Team (2025). *Qwen3 Technical Report.* Alibaba Cloud.
