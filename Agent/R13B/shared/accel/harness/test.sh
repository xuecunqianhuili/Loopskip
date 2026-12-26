#!/usr/bin/env bash
set -euo pipefail
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$base/../../env.sh" shared
cd "$base"
export CUDA_VISIBLE_DEVICES='' HOME="$base/home" TMPDIR="$base/tmp" TEMP="$base/tmp" TMP="$base/tmp"
export XDG_CACHE_HOME="$base/cache" XDG_CONFIG_HOME="$HOME/.config" XDG_DATA_HOME="$HOME/.local/share"
export XDG_STATE_HOME="$HOME/.local/state" HF_HOME="$base/cache/hf" PIP_CACHE_DIR="$base/cache/pip"
export MPLCONFIGDIR="$base/cache/mpl" XDG_RUNTIME_DIR="$base/run" TORCH_HOME="$base/cache/torch"
export TORCH_EXTENSIONS_DIR="$base/cache/ext" CUDA_CACHE_PATH="$base/cache/cuda" TRITON_CACHE_DIR="$base/cache/triton"
export NUMBA_CACHE_DIR="$base/cache/numba" TORCHINDUCTOR_CACHE_DIR="$base/cache/inductor" __GL_SHADER_DISK_CACHE_PATH="$base/cache/gl"
mkdir -p "$HOME" tmp cache run checks logs
"$PY" make_lock.py
"$PY" -u tests/test_native.py 2>&1 | tee logs/native_cpu.log
"$PY" - <<'PY'
from pathlib import Path
import json
import native_harness
Path("checks/provenance.json").write_text(json.dumps(native_harness.provenance(),sort_keys=True,indent=2)+"\n")
PY
