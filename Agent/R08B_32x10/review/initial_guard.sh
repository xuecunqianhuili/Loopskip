#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
test "$(pwd -P)" = /home/jmguo/code/LooSkip/Agent/R08B_32x10
export HOME="$PWD/runtime/home" TMPDIR="$PWD/runtime/tmp" XDG_CACHE_HOME="$PWD/runtime/cache" XDG_CONFIG_HOME="$PWD/runtime/home/.config" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export CUDA_VISIBLE_DEVICES="" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" WANDB_MODE=disabled
unset PYTHONPATH PYTHONHOME
case "${1:-inspect}" in
  inspect) cat STATUS.json; cat runtime/supervisor.json ;;
  resume|wait|preflight|gates|run) exec nice -n 19 ionice -c3 /usr/bin/python3 -IBS -u src/guard.py ;;
  _prepare|_run)
    test "$(readlink /proc/$$/fd/$2)" = "$PWD/run.lock"
    flock -n "$2"
    if test "$1" = _prepare; then file=prep; else file=runner; fi
    exec /home/jmguo/miniconda3/envs/easywam/bin/python -Bu "src/$file.py" "$2" ;;
  *) exit 2 ;;
esac
