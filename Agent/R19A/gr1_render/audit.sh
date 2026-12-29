#!/usr/bin/env bash
# Read R13 in place. All writes, including caches, go below the current R19A directory.
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
cd "$here"
export REPO=$(cd ../../.. && pwd -P)
export A=$REPO/Agent/R13A OUT=$REPO/Agent/R13B OFF=$REPO/third_git/LoopedWAM BENCH=robocasa_gr1
export D=$OUT/$BENCH/official_e_fp32 PY=/home/jmguo/miniconda3/envs/loopskip/bin/python
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="" GIT_OPTIONAL_LOCKS=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HOME=$here/home TMPDIR=$here/tmp TMP=$here/tmp TEMP=$here/tmp XDG_RUNTIME_DIR=$here/run
export XDG_CACHE_HOME=$here/cache XDG_DATA_HOME=$here/home/.local/share XDG_CONFIG_HOME=$here/home/.config XDG_STATE_HOME=$here/home/.local/state
export HF_HOME=$here/cache/hf PIP_CACHE_DIR=$here/cache/pip MPLCONFIGDIR=$here/cache/mpl TORCH_HOME=$here/cache/torch TORCH_EXTENSIONS_DIR=$here/cache/torch_ext
export NUMBA_CACHE_DIR=$here/cache/numba CUDA_CACHE_PATH=$here/cache/cuda TRITON_CACHE_DIR=$here/cache/triton TORCHINDUCTOR_CACHE_DIR=$here/cache/inductor __GL_SHADER_DISK_CACHE_PATH=$here/cache/gl
export PYTHONPATH=$D/eval:$OUT/shared/src:$OFF/src:$OFF HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p home cache run tmp v1
case "${1:-audit}" in
  differences) PYTHONPATH="" exec "$A/env/gr1/bin/python" differences.py ;;
  assets) PYTHONPATH="" "$A/env/gr1/bin/python" "$D/eval/check_runtime.py" && exec "$PY" verify_assets.py ;;
  audit|publish|check) exec "$PY" audit.py "${1:-audit}" ;;
  *) echo "usage: $0 [assets|differences|publish|audit|check]" >&2; exit 2 ;;
esac
