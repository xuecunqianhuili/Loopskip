#!/usr/bin/env bash
# Source in the isolated simulator child. R13_GPU, CUDA_VISIBLE_DEVICES and
# MUJOCO_EGL_DEVICE_ID are set by the UUID-aware launcher.
export OUT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO="$(cd "$OUT/../.." && pwd)"
export HOME="$OUT/home/gr1" TMPDIR="$OUT/tmp/gr1" XDG_CACHE_HOME="$OUT/cache/gr1" PYTHONDONTWRITEBYTECODE=1
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" HF_HOME="$XDG_CACHE_HOME/hf" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 NUMBA_DISABLE_JIT=1 PYTHONHASHSEED=0
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" XDG_CONFIG_HOME="$HOME/.config" PYTHONNOUSERSITE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
export VIRTUAL_ENV="$OUT/env/gr1" PATH="$OUT/env/gr1/bin:$PATH"
export STARVLA="$OUT/vendor/gr1/starVLA"
export PYTHONPATH="$STARVLA:$OUT/src:$REPO/third_git/LoopedWAM/experiments/robocasa_gr1"
