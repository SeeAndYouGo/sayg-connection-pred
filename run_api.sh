#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
RELOAD="${RELOAD:-true}"

if [[ ! -d ".venv" ]]; then
  echo ".venv가 없습니다. 먼저 ./setup_api.sh 를 실행하세요."
  exit 1
fi

source .venv/bin/activate

if [[ "${RELOAD}" == "true" ]]; then
  exec python -m uvicorn api.main:app --host "${HOST}" --port "${PORT}" --reload
else
  exec python -m uvicorn api.main:app --host "${HOST}" --port "${PORT}"
fi
