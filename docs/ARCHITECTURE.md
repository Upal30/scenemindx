# SceneMindX System Architecture

## High-Level Layers

1. **Video Decoding & Shared Representation (`backend/runtime/shared_engine/`)**
   - Single-pass decoding (`VideoDecoder` with OpenCV + PyAV fallback) preserving exact container timestamps and SHA256 fingerprints.
   - `SharedVideoEngine` caches 16-bin and 8-bin CLIP ViT-B/32 + R3D-18 embeddings so downstream features never re-decode the same video.
2. **Quality-Controlled Visual Perception (`backend/app/perception_qc.py` + `backend/runtime/phase4/`)**
   - `QualityControlledPerceptionEngine`: Extracts OSNet-AIN person crops in resized detection coordinates, rescales all bounding boxes to native video resolution (`meta.width × meta.height`), applies class-aware confidence thresholds, cross-class duplicate-anchor NMS, and full-frame background-anchor anomaly guards (`LOW_CONFIDENCE_DETECTION` quarantine).
   - `RefinedByteStyleTracker`: Frame-rate-independent aging (seconds + sampled steps), perspective-foreshortening containment + OSNet appearance matching, same-frame re-association before track spawning, `min_confirmed_hits >= 2`, and non-overlapping single-camera fragment consolidation.
   - `RefinedEventTimelineEngine`: Gates out-of-vocabulary R3D-18 Kinetics-400 actions (`< 0.55`), sanitizes degenerate BLIP caption repetition loops, and separates confirmed tracked objects from image-level captions (`UNVERIFIED_EVENT_PROPOSAL`).
3. **Unified Orchestration & Hardening (`backend/runtime/phase6/` + `backend/runtime/pre_web_readiness/`)**
   - `IntelligentQueryRouter` selects only required features per query.
   - `UnifiedSceneMindOrchestrator` coordinates `UnifiedEventObjectGraph`, `EvidenceFusionEngine`, `SceneMindXConfidenceEngine`, and `UnifiedTemporalMemory` (per-tenant isolated).
   - `PreWebHardenedAPI` enforces 500 MiB upload limits, allowed video extensions, token-bucket rate limiting, optional Bearer auth, prompt-injection guards, and recursive local-path redaction (`sanitize_api_payload`).
4. **Auxiliary Intelligence Services**
   - **F13 Evidence-RAG (`backend/feature_13_rag/`):** CPU `all-MiniLM-L6-v2` + SQLite + FTS5 + NumPy cosine hybrid retrieval across F01–F11, keeping F11 forensics isolated by default.
   - **Independent Explanation Engine (`backend/explanation_service/` + `backend/explanation_engine/`):** Bilingual English/Bengali explanations with strict claim verification and 5-metric person-count differentiation.
5. **Sequential 8 GB VRAM GPU Discipline**
   - FastAPI executes under `--workers 1` with a global `_gpu_lock` and explicit `release_gpu()` handoffs so Perception, MARS ONNX, Qwen3-1.7B, and Qwen3-4B never co-reside in VRAM.
6. **Frontend Workstation (`frontend/`)**
   - React 19 + TypeScript + Tailwind CSS v4 + Framer Motion + `@xyflow/react` + Recharts.
   - `VideoAnalysisPlayer.tsx` uses `ResizeObserver` exact `object-fit: contain` scaling (`scale = min(availW/frameW, availH/frameH)`) and inter-frame bounding-box interpolation for both portrait (`9:16`) and landscape (`16:9`) videos.
