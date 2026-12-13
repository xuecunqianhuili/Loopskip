#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PYTHON="${PYTHON:-python}"
CONFIG="${1:-configs/robomimic_state.local.yaml}"
if (($#)); then shift; fi
for SEED in ${SEEDS:-42 43 44}; do
  for GEAR in 0 3 6; do
    "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-4}" -m loopskip.train --config "$CONFIG" \
      train.mode=static "train.gear=$GEAR" "seed=$SEED" "output=${OUTPUT_ROOT:-outputs/baselines}/gear${GEAR}_seed${SEED}" "$@"
  done
done

