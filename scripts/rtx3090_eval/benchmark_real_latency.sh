#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PYTHON="${PYTHON:-python}"
CHECKPOINT="${1:?checkpoint required}"
shift
exec "$PYTHON" -m loopskip.eval.latency_profiler --checkpoint "$CHECKPOINT" --output "${OUTPUT:-outputs/latency.json}" \
  --device "${DEVICE:-cuda}" --compile --bf16 --steps 1 2 4 "$@"

