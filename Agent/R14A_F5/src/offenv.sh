#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
export HOME="$R14ROOT/cache/offhome" TMPDIR="$R14ROOT/cache/offtmp"
mkdir -p "$HOME" "$TMPDIR" cache/off results/off
export XDG_CACHE_HOME="$HOME" XDG_CONFIG_HOME="$HOME/config" XDG_DATA_HOME="$HOME/data" XDG_STATE_HOME="$HOME/state" MPLCONFIGDIR="$HOME/mpl" CUDA_CACHE_PATH="$HOME/cuda" TORCH_HOME="$HOME/torch" HF_HOME="$HOME/hf" TRITON_CACHE_DIR="$HOME/triton" TORCH_EXTENSIONS_DIR="$HOME/extensions" NUMBA_CACHE_DIR="$HOME/numba"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PATH="/home/jmguo/miniconda3/envs/easywam/bin:$PATH"
