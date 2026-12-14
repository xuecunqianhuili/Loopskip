#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
torchrun --standalone --nproc_per_node="${GPUS:-4}" -m loopskip.train \
    --config-name "stage1_elastic_${BENCHMARK:-robomimic}" "$@"
