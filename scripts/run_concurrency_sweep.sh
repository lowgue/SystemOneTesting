#!/usr/bin/env bash
# Sweep client concurrency against a warmed Clef/vLLM server.
# Each run uses the same question plan so only batching changes.

set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck source=scripts/_common.sh
source "scripts/_common.sh"
load_repo_env "$PWD"

export PYTHON312="${PYTHON312:-$(uv python find 3.12)}"
export REPETITIONS="${REPETITIONS:-3}"
export QUESTIONS="${QUESTIONS:-4}"
export VLLM_SYSTEMONE_URL="${VLLM_SYSTEMONE_URL:-http://127.0.0.1:8000/v1/systemone}"
export CONCURRENCIES="${CONCURRENCIES:-1 2 4 8 12 16 20}"

for concurrency in $CONCURRENCIES; do
  echo "=== concorrência $concurrency ($QUESTIONS perguntas) ===" >&2
  "$PYTHON312" scripts/test_all.py \
    --gpu \
    --no-install \
    --repetitions "$REPETITIONS" \
    --external-model clef-flash-vllm \
    --external-url "$VLLM_SYSTEMONE_URL" \
    --questions-per-request "$QUESTIONS" \
    --concurrency "$concurrency"
done

echo "Varredura concluída; relatórios em charts/reports/execucao-*" >&2
