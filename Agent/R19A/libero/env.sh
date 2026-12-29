#!/usr/bin/env bash
# Source inside the UUID-locked R19A child. CUDA_VISIBLE_DEVICES belongs to the scheduler.
export LIB19="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export PROJECT="$(realpath "$LIB19/../../..")" WAM_HARNESS_ROOT=/home/shared/RoboSIM/vla-evaluation-harness
export EASY=/home/jmguo/miniconda3/envs/easywam/bin/python
export PYTHONPATH="$LIB19:$LIB19/../src:$PROJECT/Agent/R08B_32x10/src:$PROJECT/third_git/LoopedWAM/src:$PROJECT/outputs/wam_runs/harness_deps:$WAM_HARNESS_ROOT/src:$PROJECT/simulator/LIBERO"
export PATH="/home/jmguo/miniconda3/envs/easywam/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
unset PYTHONHOME PYTHONOPTIMIZE LD_LIBRARY_PATH
export HOME="$LIB19/runtime/home" TMPDIR="$LIB19/runtime/tmp" XDG_CACHE_HOME="$LIB19/runtime/cache" XDG_CONFIG_HOME="$LIB19/runtime/home/.config"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" WANDB_MODE=disabled
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GIT_OPTIONAL_LOCKS=0 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
export LIBERO_CONFIG_PATH="$LIB19/config" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WAM_REUSE_ASSETS=1 WAM_FAST_RENDER=1 WAM_EVAL_GRAPHS=0
export WAM_HARNESS_RECORDINGS="$LIB19/recordings" TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR="$LIB19/runtime/torchinductor"
export XDG_RUNTIME_DIR="$LIB19/runtime" XDG_DATA_HOME="$LIB19/runtime/home/data" XDG_STATE_HOME="$LIB19/runtime/home/state"
export __GL_SHADER_DISK_CACHE_PATH="$LIB19/runtime/cache" __GL_SHADER_DISK_CACHE=0
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$WAM_HARNESS_RECORDINGS" "$LIB19/checks"
