#!/usr/bin/env bash
# Source before each stage. Only the resource checker can grant a GPU mapping.
export R14ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT="$(realpath "$R14ROOT/../..")"
export CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export WAM_HARNESS_ROOT=/home/shared/RoboSIM/vla-evaluation-harness
export PYTORCH_NVML_BASED_CUDA_CHECK=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$R14ROOT/src:$PROJECT/Agent/R17/src:$PROJECT/Agent/R16/src:$PROJECT/Agent/R15/src:$PROJECT/Agent/R14C/src:$PROJECT/Agent/R10F/src:$PROJECT/third_git/LoopedWAM/src:$PROJECT/outputs/wam_runs/harness_deps:$WAM_HARNESS_ROOT/src:$PROJECT/simulator/LIBERO"
export LIBERO_CONFIG_PATH="$R14ROOT/libero_config" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_REUSE_ASSETS=1 WAM_FAST_RENDER=1 WAM_EVAL_GRAPHS=0
export WAM_MAX_BATCH=4 WAM_BATCH_WAIT_MS=15 WAM_ENVS_PER_GPU=4 WAM_HARNESS_RECORDINGS="$R14ROOT/recordings"
export NO_PROXY="${NO_PROXY:-},127.0.0.1,localhost,::1" no_proxy="${no_proxy:-},127.0.0.1,localhost,::1"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export EASY=/home/jmguo/miniconda3/envs/easywam/bin/python TRAIN=/home/jmguo/miniconda3/envs/loopskip/bin/python
export XDG_CACHE_HOME="$R14ROOT/runtime/cache" TMPDIR="$R14ROOT/runtime/tmp" MPLCONFIGDIR="$R14ROOT/runtime/mpl"
export NUMBA_CACHE_DIR="$R14ROOT/runtime/numba" XDG_CONFIG_HOME="$R14ROOT/runtime/etc" CUDA_CACHE_PATH="$R14ROOT/runtime/cuda"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CONFIG_HOME" "$CUDA_CACHE_PATH" "$LIBERO_CONFIG_PATH" "$R14ROOT/logs" "$R14ROOT/checks"
cd "$R14ROOT"
if [[ ! -e "$LIBERO_CONFIG_PATH/config.yaml" ]]; then
    base="$PROJECT/simulator/LIBERO/libero/libero"
    printf '%s\n' "assets: $base/assets" "bddl_files: $base/bddl_files" "benchmark_root: $base" "datasets: $PROJECT/simulator/datasets/libero_hdf5" "init_states: $base/init_files" > "$LIBERO_CONFIG_PATH/config.yaml"
fi
umask 077
export GIT_OPTIONAL_LOCKS=0 TORCH_HOME="$R14ROOT/runtime/torch" TRITON_CACHE_DIR="$R14ROOT/runtime/triton" HF_HOME="$R14ROOT/runtime/hf"
unset CUBLAS_WORKSPACE_CONFIG
export R21C="$R14ROOT" R21B="$R14ROOT" R21="$R14ROOT" R17="$R14ROOT" MASTER_ADDR=127.0.0.1 MASTER_PORT=47329
export PATH=/home/jmguo/miniconda3/envs/easywam/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin
unset LD_LIBRARY_PATH  # R14C used bundled PyTorch runtime, including cuDNN 9.19
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy SSH_AUTH_SOCK SSH_TTY PYTHONOPTIMIZE
export PYTHONHASHSEED=42 HF_DATASETS_OFFLINE=1
