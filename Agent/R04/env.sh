R=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export R PARENT=$(realpath "$R/../..") TZ=Asia/Shanghai
export FIVE="$PARENT/experiments/2026-12-15/05-ten-hour"
cd "$R/work"
source /home/jmguo/miniconda3/etc/profile.d/conda.sh
conda activate easywam
export PYTHONPATH="$R" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_NVML_BASED_CUDA_CHECK=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="" MUJOCO_EGL_DEVICE_ID=0
if [[ -n "${1:-}" ]];then
    export R04_GPU="$1"
    read -r CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID < <(python "$R/mapping.py" "$1") || return 1
    [[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || return 1
fi
export WAM_HARNESS_ROOT=/home/shared/RoboSIM/vla-evaluation-harness
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$R/raw/cache" TMPDIR="$R/raw/tmp" MPLCONFIGDIR="$R/raw/mpl" NUMBA_CACHE_DIR="$R/raw/numba" XDG_CONFIG_HOME="$R/raw/etc" CUDA_CACHE_PATH="$R/raw/cuda_cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CONFIG_HOME" "$CUDA_CACHE_PATH"
source scripts/wam_libero/accelerated_env.sh
source scripts/wam_libero/harness_env.sh
export WAM_EVAL_GRAPHS=0 WAM_HARNESS_RECORDINGS="$R/recordings"
