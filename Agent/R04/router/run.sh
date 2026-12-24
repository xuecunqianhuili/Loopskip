#!/usr/bin/env bash
# R04 only. Caller passes comma-separated full, CUDA-verified GPU UUIDs.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
cd "$D/../work"
export PATH="/home/jmguo/miniconda3/envs/loopskip/bin:$PATH"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TORCHINDUCTOR_COMPILE_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTORCH_NVML_BASED_CUDA_CHECK=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export XDG_CACHE_HOME="$D/cache" TMPDIR="$D/cache/tmp" CUDA_CACHE_PATH="$D/cache/cuda"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$D/logs"
source scripts/wam_libero/accelerated_env.sh
unset WAM_STREAM_SHARDS
if [[ "$1" == "--audit" ]]; then
    export CUDA_VISIBLE_DEVICES=''
fi
exec python -u "$D/phase3.py" "$@"
