#!/usr/bin/env bash
# Start in an independent experiment directory. GPU visibility is scoped to each child.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/miniconda3/envs/loopskip/bin:$PATH" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1
export TORCHINDUCTOR_COMPILE_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True
source scripts/wam_libero/accelerated_env.sh
exec python -u scripts/wam_libero/iteration.py "$@"
