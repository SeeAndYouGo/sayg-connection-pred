#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

if [[ ! -d ".venv" ]]; then
  echo ".venv가 없습니다. 먼저 ./setup_api.sh 를 실행하세요."
  exit 1
fi

source .venv/bin/activate

echo "prediction_* 테이블을 최신 계수로 갱신합니다..."
python scripts/refresh_prediction_tables.py --source db

echo "API 서버를 실행합니다..."
exec ./run_api.sh
