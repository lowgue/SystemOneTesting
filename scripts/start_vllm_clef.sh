#!/usr/bin/env bash
# Start one warmed vLLM server for the Clef/System One benchmark.
# Environment variables below keep caches and the virtualenv on /models.

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT_DIR/scripts/_common.sh"
load_repo_env "$ROOT_DIR"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/models/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/models/cache/uv-python}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/models/cache/pip}"
export HF_HOME="${HF_HOME:-/models/cache/huggingface}"
export VLLM_ENV="${VLLM_ENV:-/models/venvs/systemone-vllm-cu130}"
export PYTHON312="${PYTHON312:-$(uv python find 3.12)}"

: "${PYTHON312:?Defina PYTHON312 ou instale Python 3.12 com uv}"
[[ -x "$VLLM_ENV/bin/vllm" ]] || {
  echo "ERRO: vLLM não encontrado em $VLLM_ENV/bin/vllm" >&2
  exit 2
}

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_processes="$(nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader 2>/dev/null || true)"
  if [[ -n "$gpu_processes" ]]; then
    echo "ERRO: já existem processos usando a GPU antes de iniciar o vLLM:" >&2
    echo "$gpu_processes" >&2
    echo "Encerre-os e tente novamente. Exemplos: 'sudo systemctl stop ollama', 'ollama stop <modelo>' ou 'pkill -f \"vllm serve\"'." >&2
    exit 3
  fi
fi

HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"
MODEL="${VLLM_MODEL:-Cloudflare/clef-flash}"

echo "Servidor vLLM externo: $MODEL em http://$HOST:$PORT/v1/systemone" >&2
exec "$VLLM_ENV/bin/vllm" serve "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --max-model-len "${VLLM_MAX_MODEL_LEN:-4096}" \
  --max-num-seqs "${VLLM_MAX_NUM_SEQS:-32}" \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.9}" \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --enable-per-request-metrics \
  --logprobs-mode raw_logprobs \
  --trust-remote-code
