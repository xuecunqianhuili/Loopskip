# Sourced by worker.records inside the simulator child only.
set -eu
umask 077
ulimit -c 0
cd "$OUT"
export HOME=$OUT/home TMPDIR=$OUT/tmp TMP=$OUT/tmp TEMP=$OUT/tmp XDG_RUNTIME_DIR=$OUT/run
export XDG_CACHE_HOME=$OUT/cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share XDG_STATE_HOME=$HOME/.local/state
export PIP_CACHE_DIR=$XDG_CACHE_HOME/pip PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HOME=$XDG_CACHE_HOME/hf
export NUMBA_CACHE_DIR=$XDG_CACHE_HOME/numba MPLCONFIGDIR=$XDG_CACHE_HOME/mpl TORCH_EXTENSIONS_DIR=$XDG_CACHE_HOME/torch_extensions
export CUDA_CACHE_PATH=$XDG_CACHE_HOME/cuda TORCH_HOME=$XDG_CACHE_HOME/torch TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export WARP_CACHE_PATH=$XDG_CACHE_HOME/warp __GL_SHADER_DISK_CACHE_PATH=$XDG_CACHE_HOME/gl TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$A/env/vulkan/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
case "$BENCH" in
    robotwin)
        export CUDA_VISIBLE_DEVICES="${R13_SIM_UUID:?}"
        export TWIN_ROOT=$OUT/RoboTwin VIRTUAL_ENV=$A/env/twin
        export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/jmguo/miniconda3/envs/loopskip/lib
        export PYTHONPATH=$A/src:$TWIN_ROOT:$TWIN_ROOT/script:$TWIN_ROOT/description/utils
        ;;
    robocasa_gr1)
        export NUMBA_DISABLE_JIT=1 OPENBLAS_NUM_THREADS=2 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
        export STARVLA=$A/vendor/gr1/starVLA VIRTUAL_ENV=$A/env/gr1
        export PYTHONPATH=$STARVLA:$A/src:$OFF/experiments/robocasa_gr1
        ;;
    *) exit 2;;
esac
export PATH=$VIRTUAL_ENV/bin:$PATH
mkdir -p "$WARP_CACHE_PATH"
