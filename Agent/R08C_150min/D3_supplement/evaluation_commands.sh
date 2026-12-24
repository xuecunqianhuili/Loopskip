#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")/.."
test "$(pwd -P)" = /home/jmguo/code/LooSkip/Agent/R08C_150min
export HOME="$PWD/runtime/home" TMPDIR="$PWD/runtime/tmp" XDG_CACHE_HOME="$PWD/runtime/cache" XDG_CONFIG_HOME="$PWD/runtime/home/.config" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export CUDA_VISIBLE_DEVICES="" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" WANDB_MODE=disabled
unset PYTHONPATH PYTHONHOME
export PROJECT=/home/jmguo/code/LooSkip WAM_HARNESS_ROOT=/home/shared/RoboSIM/vla-evaluation-harness
export PYTHONPATH="$PWD/D3_supplement:$PWD/src:$PROJECT/third_git/LoopedWAM/src:$PROJECT/outputs/wam_runs/harness_deps:$WAM_HARNESS_ROOT/src:$PROJECT/simulator/LIBERO"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GIT_OPTIONAL_LOCKS=0 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
export LIBERO_CONFIG_PATH="$PWD/runtime/libero_config" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WAM_REUSE_ASSETS=1 WAM_FAST_RENDER=1 WAM_EVAL_GRAPHS=0
export WAM_HARNESS_RECORDINGS="$PWD/recordings" TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR="$PWD/runtime/torchinductor"
export XDG_RUNTIME_DIR="$PWD/runtime" XDG_DATA_HOME="$PWD/runtime/home/data" XDG_STATE_HOME="$PWD/runtime/home/state" PYTHONUNBUFFERED=1
export __GL_SHADER_DISK_CACHE_PATH="$PWD/runtime/cache" __GL_SHADER_DISK_CACHE=0
EASY=/home/jmguo/miniconda3/envs/easywam/bin/python
case "${1:-inspect}" in
 inspect) cat STATUS.json ;;
 run|resume) exec nice -n 15 ionice -c3 "$EASY" -Bu D3_supplement/eval_guard.py ;;
 verify) exec nice -n 19 ionice -c3 "$EASY" -Bu -m verify_c ;;
 summary) exec nice -n 19 ionice -c3 "$EASY" -Bu -m stats_c ;;
 *) exit 2 ;;
esac
