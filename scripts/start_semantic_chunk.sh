#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PROJECT_ROOT
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

mkdir -p "${PROJECT_ROOT}/runtime/log"

python "${PROJECT_ROOT}/src/server/semantic_chunk.py" \
  > "${PROJECT_ROOT}/runtime/log/semantic_chunk.log" 2>&1 &

echo $! > "${PROJECT_ROOT}/runtime/log/semantic_chunk.pid"
echo "semantic_chunk started"
