# SceneMindX Features (F01–F12 + F13 Evidence-RAG)

## Core 12 Video Intelligence Features

- **F01 — Automatic Event Timeline:** Multimodal CLIP + R3D-18 change-point proposals with Temporal NMS, native-grounded object lists, 0.55 Kinetics-400 action gating, and separated image-level BLIP captions (`UNVERIFIED_EVENT_PROPOSAL`).
- **F02 — Multi-Event Reasoning:** Pairwise temporal/semantic event relationship inference (`BEFORE`, `AFTER`, `OVERLAPS`, `CO_OCCURS`, `INTERACTS`, `UNKNOWN`) and grounded multi-event QA.
- **F03 — Event Sequence Analysis:** Chronological ordering, sequence consistency scoring, reversal sensitivity audit, missing-event gap hypotheses, and explicitly uncertain next-event forecasts.
- **F04 — Temporal Relationship Graph:** Structured graph linking event nodes, object nodes, and temporal/spatial edges via `UnifiedEventObjectGraph`.
- **F05 — Object-Centric Temporal Memory:** SSDLite320 COCO detection + `RefinedByteStyleTracker` + CPU OSNet-AIN appearance embeddings + 5 distinct person-counting metrics (`Person Detections`, `Active Person Tracks`, `Unique Person Track IDs`, `Max Simultaneous Person Tracks`, `Track Fragmentation`).
- **F06 — Event-to-Object Relationship:** Conservative 4-level visual grounding (`PRESENT_DURING_EVENT`, `SPATIALLY_ASSOCIATED`, `INTERACTION_CANDIDATE`, `VERIFIED_SEMANTIC_INTERACTION` — never auto-verified without human labels).
- **F07 — Event Chain Analysis & VideoQA:** Multi-hop event chain ranking (`V10` ActivityNet Macro-F1 `0.7147`) and semantic causal VideoQA (`V10` NExT-QA Acc `0.5053`).
- **F08 — Event Replay:** Natural-language moment retrieval across 16-bin CLIP/R3D/BLIP features with duration penalties and Temporal NMS.
- **F09 — Interactive Event Graph:** Editable React Flow event-object graph with structural audit, duplicate detection, and timestamp bounds repair.
- **F10 — HDEAP (Hypothesis-Driven Evidence Acquisition and Analysis Pipeline):** Structured hypothesis parsing, multi-scale candidate retrieval, duration-penalized ranking, sequential acquisition budget, and conservative verdict (`SUPPORTED_CANDIDATE_EVIDENCE`, `CONTESTED`, `INSUFFICIENT_EVIDENCE`; never auto-declares verified contradictions from low similarity alone).
- **F11 — Partial AI Manipulation Detection:** Vector Institute MARS ONNX attribution preserving `video_score`, `frame_contrib`, `patch_contrib`, and suspicious timestamp intervals (strictly isolated from semantic evidence).
- **F12 — Intelligent Chatbot:** Grounded conversational interface backed by `Qwen/Qwen3-1.7B` + QLoRA adapter (4-bit sequential) and deterministic evidence-grounded fallback.

## Auxiliary Capability: F13 — Evidence-RAG

`backend/feature_13_rag/` indexes completed F01–F11 structured analysis outputs into SQLite + FTS5 + CPU `all-MiniLM-L6-v2` embeddings for hybrid semantic/lexical retrieval and grounded EN/BN/Banglish Q&A. It is an auxiliary retrieval service rather than a newly trained vision model.
