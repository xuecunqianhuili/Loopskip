#!/usr/bin/env bash
# Source from Agent/R19A/v2/latency for CPU regression checks only.
export REPO="$(realpath ../../../..)" PY=/home/jmguo/miniconda3/envs/loopskip/bin/python
export PYTHONPATH="$REPO/Agent/R19A/v2/src:$REPO/Agent/R13A/src:$REPO/third_git/LoopedWAM/src:$REPO/third_git/LoopedWAM:$REPO/Agent/R13B/shared/src"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="" GIT_OPTIONAL_LOCKS=0
export HOME="$PWD/runtime/home" TMPDIR="$PWD/runtime/tmp" XDG_CACHE_HOME="$PWD/runtime/cache" XDG_CONFIG_HOME="$PWD/runtime/home"
export HF_HOME="$PWD/runtime/cache/hf" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TMPDIR"
