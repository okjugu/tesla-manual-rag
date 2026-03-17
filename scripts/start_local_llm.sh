#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOCAL_LLM_MODEL_NAME="${LOCAL_LLM_MODEL_NAME:-}"

if [[ -z "${LOCAL_LLM_MODEL_NAME}" ]]; then
  echo "LOCAL_LLM_MODEL_NAME is not set"
  exit 1
fi

mkdir -p "${PROJECT_ROOT}/runtime/log"

vllm serve "${LOCAL_LLM_MODEL_NAME}" \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.7 \
  > "${PROJECT_ROOT}/runtime/log/local_llm.log" 2>&1 &

echo $! > "${PROJECT_ROOT}/runtime/log/local_llm.pid"
echo "local llm started"
