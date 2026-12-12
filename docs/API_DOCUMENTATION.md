# SceneMindX API Documentation (`/api/v1/*`)

Interactive OpenAPI / Swagger docs are served live at `http://127.0.0.1:8000/docs`.

## Core Video & Feature Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/video/upload` | Validate extension (`.mp4/.avi/.mov/.mkv/.webm`), enforce `<= 500 MiB` limit, store in per-tenant sandbox, return opaque `video_ref`. |
| `GET` | `/api/v1/videos` | List uploaded videos for the current `X-Tenant-ID`. |
| `GET` | `/api/v1/video/{video_ref}/stream` | Stream uploaded video bytes to the HTML5 player without exposing filesystem paths. |
| `POST` | `/api/v1/video/analyze` | Run full sequential 12-feature analysis + automatic F13 Evidence-RAG indexing. |
| `POST` | `/api/v1/video/ask` | Query the video via `HardenedSceneMindOrchestrator` + bilingual `SceneMindXConnector`. |
| `POST` | `/api/v1/video/hypothesis` | Execute Feature 10 HDEAP hypothesis-driven evidence investigation. |
| `POST` | `/api/v1/video/manipulation` | Execute Feature 11 MARS partial AI manipulation attribution. |
| `POST` | `/api/v1/video/features` | Execute an explicit subset of features (`feature_ids`). |
| `GET` | `/api/v1/jobs/{job_id}` | Inspect execution job status and summary. |
| `GET` | `/api/v1/video/{video_id}/timeline` | Retrieve F01 chronological timeline proposals. |
| `GET` | `/api/v1/video/{video_id}/events` | Retrieve events and F02/F04 temporal relations. |
| `GET` | `/api/v1/video/{video_id}/objects` | Retrieve F05 tracks, identity hypotheses, `person_metrics`, and `tracking_diagnostics`. |
| `GET` | `/api/v1/video/{video_id}/evidence` | Retrieve tenant-scoped fused evidence items. |
| `GET` | `/api/v1/system/health` | System readiness, model registry check, and GPU telemetry. |
| `POST` | `/api/v1/system/release-gpu` | Explicitly unload cached GPU stages and reclaim VRAM. |
| `GET` | `/api/v1/models/registry` | Return 12-feature model registry metadata (paths redacted). |
| `GET` | `/api/v1/research/annotation-queue` | Read-only HITL pre-annotation queue view. |
| `GET` | `/api/v1/research/reports` | Sanitized Phase 6.5 / 6.6 evaluation summary reports. |

## Feature 13 — Evidence-RAG Endpoints (`/api/v1/rag/*`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/v1/rag/health` | CPU SQLite + FTS5 + MiniLM health & auxiliary registration status. |
| `GET` | `/api/v1/rag/status/{video_id}` | Indexed chunk count & feature coverage for a video. |
| `POST` | `/api/v1/rag/index` | Index or re-index completed analysis outputs for a video. |
| `POST` | `/api/v1/rag/search` | Hybrid cosine + FTS5/BM25 evidence chunk retrieval. |
| `POST` | `/api/v1/rag/ask` | Evidence-grounded RAG Q&A (deterministic or sequential F12 Qwen3). |
| `DELETE` | `/api/v1/rag/index/{video_id}` | Delete tenant-scoped RAG index entries for a video. |

## Independent Explanation Engine Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/explain` | Deterministic/API bilingual EN/BN grounded explanation (CPU-only). |
| `POST` | `/api/v1/explanation/generate` | Independent Qwen3-4B / fallback bilingual explanation with claim verification. |
| `POST` | `/api/v1/explanation/follow-up` | Multi-turn session-scoped bilingual follow-up explanation. |
| `GET` | `/api/v1/explanation/health` | Explanation Engine provider health and VRAM safety state. |
| `GET` | `/api/v1/explanation/models` | Explanation Engine model inventory. |
| `POST` | `/api/v1/explanation/feedback` | Record user feedback rating for an explanation turn. |
