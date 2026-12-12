# Deployment & Environment Guide

## Prerequisites

- **OS:** Windows 10/11 (primary) or Linux/macOS
- **Python:** 3.12+
- **Node.js:** 22+ (tested on Node 26.5.0 / npm 11.17.0)
- **Git + Git LFS:** Required to pull `models/adapters/feature_12_chatbot_adapter_fixed/adapter_model.safetensors` (`66.55 MB`)
- **GPU (Recommended):** NVIDIA CUDA 12.4 GPU with >= 8 GB VRAM (CPU fallback supported for API, RAG, and deterministic explanations)

## Environment Variables (`.env`)

Copy `.env.example` to `.env`. All paths default to relative locations inside `SCENEMINDX_ROOT`:
- `SCENEMINDX_ROOT`, `SCENEMINDX_MODELS_DIR`, `SCENEMINDX_DATA_DIR`, `SCENEMINDX_UPLOAD_DIR`
- `SCENEMINDX_DATABASE_PATH`, `RAG_DATABASE_PATH`
- `API_HOST=127.0.0.1`, `API_PORT=8000`, `FRONTEND_API_URL=http://127.0.0.1:8000`, `VITE_API_BASE_URL=http://127.0.0.1:8000`
- `SCENEMINDX_API_TOKEN` (optional Bearer auth), `HF_TOKEN` (optional HuggingFace token)

## Windows Setup & Launch

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
.venv\Scripts\python.exe scripts/download_models.py
powershell -ExecutionPolicy Bypass -File scripts/run_windows.ps1
```

## Security & Operational Notes

- Always run Uvicorn with `--workers 1` when using an 8 GB VRAM GPU so `_gpu_lock` prevents concurrent GPU model loading.
- All API responses pass through `sanitize_api_payload` to redact local filesystem paths.
- Tenant isolation is enforced via `X-Tenant-ID` across uploads, memory buckets, evidence endpoints, and F13 RAG indexes.
