#!/usr/bin/env bash
# Run the Clef/vLLM latency sweep for 2, 4, 8, and 16 questions per request.
# Requires an already warmed external vLLM server and the local Python environment.

set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck source=scripts/_common.sh
source "scripts/_common.sh"
load_repo_env "$PWD"

export PYTHON312="${PYTHON312:-$(uv python find 3.12)}"
export REPETITIONS="${REPETITIONS:-3}"
export VLLM_SYSTEMONE_URL="${VLLM_SYSTEMONE_URL:-http://127.0.0.1:8000/v1/systemone}"

for questions in 2 4 8 16; do
  echo "=== $questions perguntas por request ===" >&2
  "$PYTHON312" scripts/test_all.py \
    --gpu \
    --no-install \
    --repetitions "$REPETITIONS" \
    --external-model clef-flash-vllm \
    --external-url "$VLLM_SYSTEMONE_URL" \
    --questions-per-request "$questions"
done

echo "Varredura concluída; relatórios em charts/reports/execucao-*" >&2
