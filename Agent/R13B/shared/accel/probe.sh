#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ! "$1" =~ ^(robotwin|robocasa_gr1)$ || ! "$2" =~ ^[0-7]$ ]]; then
    echo 'Usage: probe.sh robotwin|robocasa_gr1 GPU_ID' >&2
    exit 2
fi
shared="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$shared/env.sh" "$1"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONOPTIMIZE
export PROBE_ROOT="$D/checks/accel_probe/$(date +%s%N)"
mkdir -p "$D/checks/accel_probe"
mkdir "$PROBE_ROOT"
cd "$PROBE_ROOT"
mkdir -p home tmp cache runtime
export HOME="$PWD/home" TMPDIR="$PWD/tmp" TEMP="$PWD/tmp" TMP="$PWD/tmp" XDG_RUNTIME_DIR="$PWD/runtime"
export XDG_CACHE_HOME="$PWD/cache" XDG_CONFIG_HOME="$HOME/.config" XDG_DATA_HOME="$HOME/.local/share" XDG_STATE_HOME="$HOME/.local/state"
export HF_HOME="$PWD/cache/hf" PIP_CACHE_DIR="$PWD/cache/pip" MPLCONFIGDIR="$PWD/cache/mpl" NUMBA_CACHE_DIR="$PWD/cache/numba"
export TORCH_HOME="$PWD/cache/torch" TORCH_EXTENSIONS_DIR="$PWD/cache/ext" CUDA_CACHE_PATH="$PWD/cache/cuda"
export TRITON_CACHE_DIR="$PWD/cache/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" __GL_SHADER_DISK_CACHE_PATH="$PWD/cache/gl"
export WARP_CACHE_PATH="$PWD/cache/warp"
printf 'Probe output %s\n' "$PROBE_ROOT"
exec "$PY" -u "$shared/accel/probe.py" "$2"
