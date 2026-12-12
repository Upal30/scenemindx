#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== SceneMindX Linux/macOS Setup ==="
python3 --version
node --version
npm --version

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r backend/requirements.txt

(cd frontend && npm ci)

mkdir -p data/uploads data/rag data/cache \
  models/shared_pretrained/hf_cache \
  models/shared_pretrained/torch_cache \
  models/shared_pretrained/blip_image_captioning_base

[ -f ".env" ] || cp .env.example .env

.venv/bin/python scripts/verify_models.py --bundled-only
echo "Setup complete. Run ./scripts/run.sh to start SceneMindX."
