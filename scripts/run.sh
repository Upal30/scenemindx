#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
API_HOST="${API_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-8000}"

(cd "$REPO_ROOT/backend" && "$REPO_ROOT/.venv/bin/python" -m uvicorn app.server:app --host "$API_HOST" --port "$API_PORT" --workers 1) &
BACK_PID=$!

(cd "$REPO_ROOT/frontend" && npm run dev -- --host 127.0.0.1 --port 5173) &
FRONT_PID=$!

trap 'kill "$BACK_PID" "$FRONT_PID" 2>/dev/null || true' EXIT
echo "Backend : http://${API_HOST}:${API_PORT}/api/v1/system/health"
echo "Frontend: http://127.0.0.1:5173"
wait
