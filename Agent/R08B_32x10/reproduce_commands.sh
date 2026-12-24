#!/bin/bash
# bash reproduce_commands.sh inspect        read local progress only
# bash reproduce_commands.sh preflight      lock + ownership + complete file/commit audit
# bash reproduce_commands.sh prepare        also verify tower provenance and assembly
# bash reproduce_commands.sh smoke          real B4 service startup, one action, no scoring
# bash reproduce_commands.sh gates          isolated G1/G2, pass/replay G3 is required again inside run
# bash reproduce_commands.sh run            supervised G0–G3, B4, wait for B1, independent checks
# bash reproduce_commands.sh resume         verify locks and complete-wave digests, re-run G3
# bash reproduce_commands.sh wait           same resource supervisor as resume
# bash reproduce_commands.sh summary        locked, from completed groups
# bash reproduce_commands.sh verify         locked, independent complete-run validation
set -eu
umask 077
cd "$(dirname "$0")"
test "$(pwd -P)" = /home/jmguo/code/LooSkip/Agent/R08B_32x10
export HOME="$PWD/runtime/home" TMPDIR="$PWD/runtime/tmp" XDG_CACHE_HOME="$PWD/runtime/cache" XDG_CONFIG_HOME="$PWD/runtime/home/.config" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export CUDA_VISIBLE_DEVICES="" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" WANDB_MODE=disabled
unset PYTHONPATH PYTHONHOME
export PROJECT=/home/jmguo/code/LooSkip WAM_HARNESS_ROOT=/home/shared/RoboSIM/vla-evaluation-harness
export PYTHONPATH="$PWD/src:$PROJECT/third_git/LoopedWAM/src:$PROJECT/outputs/wam_runs/harness_deps:$WAM_HARNESS_ROOT/src:$PROJECT/simulator/LIBERO"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GIT_OPTIONAL_LOCKS=0 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
export LIBERO_CONFIG_PATH="$PWD/runtime/libero_config" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WAM_REUSE_ASSETS=1 WAM_FAST_RENDER=1 WAM_EVAL_GRAPHS=0
export WAM_HARNESS_RECORDINGS="$PWD/recordings" TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR="$PWD/runtime/torchinductor"
export XDG_RUNTIME_DIR="$PWD/runtime" XDG_DATA_HOME="$PWD/runtime/home/data" XDG_STATE_HOME="$PWD/runtime/home/state" PYTHONUNBUFFERED=1
export __GL_SHADER_DISK_CACHE_PATH="$PWD/runtime/cache" __GL_SHADER_DISK_CACHE=0
EASY=/home/jmguo/miniconda3/envs/easywam/bin/python
case "${1:-inspect}" in
  inspect) cat STATUS.json; cat runtime/supervisor.json ;;
  preflight|smoke|gates|run|wait|resume|prepare) exec nice -n 10 ionice -c3 "$EASY" -Bu src/controller.py "$1" ;;
  summary|verify) exec nice -n 19 ionice -c3 "$EASY" -Bu -c 'import sys,guard; lock,_=guard.init(); import report,verify; print(verify.validate() if sys.argv[1]=="verify" else report.build(final=False))' "$1" ;;
  *) exit 2 ;;
esac
