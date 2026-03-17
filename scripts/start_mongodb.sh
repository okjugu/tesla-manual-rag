#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME_ROOT="${RUNTIME_ROOT:-${PROJECT_ROOT}/runtime}"
MONGOD_BIN="${MONGOD_BIN:-mongod}"

mkdir -p "${RUNTIME_ROOT}/data/mongodb/data"
mkdir -p "${RUNTIME_ROOT}/data/mongodb/log"

"${MONGOD_BIN}" \
  --port "${MONGO_PORT:-27017}" \
  --dbpath "${RUNTIME_ROOT}/data/mongodb/data" \
  --logpath "${RUNTIME_ROOT}/data/mongodb/log/mongodb.log" \
  --bind_ip 0.0.0.0 \
  --fork

echo "mongodb started"
