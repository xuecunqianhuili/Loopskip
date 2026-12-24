R=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export R PARENT=$(realpath "$R/../..") TZ=Asia/Shanghai
export FIVE="$PARENT/experiments/2026-12-15/05-ten-hour"
cd "$R/work"
source /home/jmguo/miniconda3/etc/profile.d/conda.sh
conda activate easywam
export PYTHONPATH="$R" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_NVML_BASED_CUDA_CHECK=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${1:-}" MUJOCO_EGL_DEVICE_ID="${2:-${1:-0}}"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-5]?$ && "$MUJOCO_EGL_DEVICE_ID" =~ ^[0-6]$ ]] || { echo 'Check CUDA ordinal and PCI map, excluded server GPU 7';return 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$R/raw/cache" TMPDIR="$R/raw/tmp" MPLCONFIGDIR="$R/raw/mpl" NUMBA_CACHE_DIR="$R/raw/numba" XDG_CONFIG_HOME="$R/raw/etc" CUDA_CACHE_PATH="$R/raw/cuda_cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CONFIG_HOME" "$CUDA_CACHE_PATH"
source scripts/wam_libero/accelerated_env.sh
source scripts/wam_libero/harness_env.sh
export WAM_EVAL_GRAPHS=0 WAM_HARNESS_RECORDINGS="$R/recordings"
