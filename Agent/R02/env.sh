R=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export R PARENT=$(realpath "$R/../..")
cd "$R/work"
source /home/jmguo/miniconda3/etc/profile.d/conda.sh
conda activate easywam
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONPATH="$R" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${R01_THREADS:-5} MKL_NUM_THREADS=${R01_THREADS:-5} OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export XDG_CACHE_HOME="$R/raw/cache" TMPDIR="$R/raw/tmp" MPLCONFIGDIR="$R/raw/mpl" NUMBA_CACHE_DIR="$R/raw/numba" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
source scripts/wam_libero/harness_env.sh
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LIBGL_ALWAYS_SOFTWARE=1 MESA_SHADER_CACHE_DISABLE=true LP_NUM_THREADS=1 MUJOCO_EGL_DEVICE_ID=8
export TZ=Asia/Shanghai XDG_CONFIG_HOME="$R/raw/etc" WANDB_MODE=disabled WAM_EVAL_GRAPHS=0 WAM_REUSE_ASSETS=0
