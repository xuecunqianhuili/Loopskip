#!/bin/bash
set -eu
umask 077
ulimit -c 0
export REPO=/home/jmguo/code/LooSkip
export B=$REPO/Agent/R19B/v2 OLD=$REPO/Agent/R13B OFF=$REPO/third_git/LoopedWAM PY=/home/jmguo/miniconda3/envs/loopskip/bin/python
export BENCH=${1:-control}
case "$BENCH" in control|robocasa_gr1) ;; *) exit 2 ;; esac
export D=$B/$BENCH
cd "$B"
export HOME=$D/home TMPDIR=$D/tmp TEMP=$D/tmp TMP=$D/tmp XDG_CACHE_HOME=$D/cache XDG_CONFIG_HOME=$D/home/.config XDG_DATA_HOME=$D/home/.local/share XDG_STATE_HOME=$D/home/.local/state HF_HOME=$D/cache/hf PIP_CACHE_DIR=$D/cache/pip MPLCONFIGDIR=$D/cache/mpl
export GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ARROW_NUM_THREADS=1
export PYTHONPATH=$B/src:$OLD/$BENCH/src:$OLD/shared/src:$OFF/src:$OFF
export XDG_RUNTIME_DIR=$D/run TORCH_HOME=$D/cache/torch TORCH_EXTENSIONS_DIR=$D/cache/ext CUDA_CACHE_PATH=$D/cache/cuda TRITON_CACHE_DIR=$D/cache/triton NUMBA_CACHE_DIR=$D/cache/numba TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor __GL_SHADER_DISK_CACHE_PATH=$D/cache/gl
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NCCL_DEBUG=WARN HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NCCL_RAS_ENABLE=0
