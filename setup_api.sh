#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

if [[ ! -f ".env" ]]; then
  echo ".env 파일이 없습니다. .env를 먼저 생성하세요."
  exit 1
fi

require_env() {
  local key="$1"
  local value
  value="$(grep -E "^${key}=" .env | head -n 1 | cut -d'=' -f2- || true)"
  if [[ -z "${value}" ]]; then
    echo ".env의 ${key} 값을 채워주세요."
    exit 1
  fi
}

require_env "SEEANDYOUGO_DB_HOST"
require_env "SEEANDYOUGO_DB_USER"
require_env "SEEANDYOUGO_DB_PASSWORD"
require_env "SEEANDYOUGO_DB_NAME"

if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo "초기 설정이 완료되었습니다."
echo "다음 실행: ./build_and_run_api.sh"
