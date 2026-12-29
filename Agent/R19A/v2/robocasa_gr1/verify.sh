#!/usr/bin/env bash
# CPU-only, old artifacts stay read-only, private caches and output.
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
cd "$here"
export REPO=$(cd ../../../.. && pwd -P)
export A=$REPO/Agent/R13A OUT=$REPO/Agent/R13B OFF=$REPO/third_git/LoopedWAM BENCH=robocasa_gr1
export D=$OUT/$BENCH/official_e_fp32 PY=/home/jmguo/miniconda3/envs/loopskip/bin/python
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="" GIT_OPTIONAL_LOCKS=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HOME=$here/home TMPDIR=$here/tmp TMP=$here/tmp TEMP=$here/tmp XDG_RUNTIME_DIR=$here/run
export XDG_CACHE_HOME=$here/cache XDG_DATA_HOME=$here/home/.local/share XDG_CONFIG_HOME=$here/home/.config XDG_STATE_HOME=$here/home/.local/state
export HF_HOME=$here/cache/hf PIP_CACHE_DIR=$here/cache/pip MPLCONFIGDIR=$here/cache/mpl TORCH_HOME=$here/cache/torch TORCH_EXTENSIONS_DIR=$here/cache/torch_ext
export NUMBA_CACHE_DIR=$here/cache/numba CUDA_CACHE_PATH=$here/cache/cuda TRITON_CACHE_DIR=$here/cache/triton TORCHINDUCTOR_CACHE_DIR=$here/cache/inductor __GL_SHADER_DISK_CACHE_PATH=$here/cache/gl
export PYTHONPATH=$D/eval:$OUT/shared/src:$OFF/src:$OFF HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p home cache run tmp
printf '%s  %s\n' 7badfa6e10896c24b40deb868a8c157472f83ded795763f878ecc25dc6233e1f "$D/eval/check_runtime.py" \
    09e4c4671288a7591cfbe6128b698e7f066ee835a1cd377d02a42ddd736b8c75 "$here/../../gr1_render/verify_assets.py" | sha256sum --check --quiet
PYTHONPATH="" "$A/env/gr1/bin/python" -B "$D/eval/check_runtime.py"
if [[ "$#" -gt 0 ]]; then
  [[ "$#" -eq 1 && "$1" == "--assets" ]] || exit 2
  proof=$(mktemp -d "$here/tmp/asset-scan-XXXXXXXX")
  trap 'rm -f "$proof/v1/verified_assets.json"; rmdir "$proof/tmp" "$proof/v1" "$proof"' EXIT
  mkdir "$proof/tmp" "$proof/v1"
  (cd "$proof" && "$PY" -B "$here/../../gr1_render/verify_assets.py")
  cmp "$here/../../gr1_render/v1/verified_assets.json" "$proof/v1/verified_assets.json"
  mv "$proof/v1/verified_assets.json" "$here/verified_assets.json"
else
  exec "$PY" -B "$here/verify.py"
fi
