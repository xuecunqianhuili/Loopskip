#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 PYTHONNOUSERSITE=1
export HOME="$PWD/home" TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache"
export HF_HOME="$XDG_CACHE_HOME/hf" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false R13_NATIVE_T5=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/..:$PWD/../../src:$PWD/../../../R13A/src:$PWD/../../../../third_git/LoopedWAM/src:$PWD/../../../../third_git/LoopedWAM"
exec /home/jmguo/miniconda3/envs/loopskip/bin/python -Bu cpu_gate.py "$@"
