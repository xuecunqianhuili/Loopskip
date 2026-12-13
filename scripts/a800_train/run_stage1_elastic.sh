#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PYTHON="${PYTHON:-python}"
CONFIG="${1:-configs/robomimic_state.local.yaml}"
if (($#)); then shift; fi
exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-4}" -m loopskip.train --config "$CONFIG" "$@"

