#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
d=$(pwd -P)
mkdir -p "$d"/{tmp,home,cache}
export HOME="$d/home" TMPDIR="$d/tmp" TMP="$d/tmp" TEMP="$d/tmp"
export HF_HOME="$d/cache/hf" XDG_CACHE_HOME="$d/cache" PIP_CACHE_DIR="$d/cache/pip" MPLCONFIGDIR="$d/cache/mpl" NUMBA_CACHE_DIR="$d/cache/numba"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="" CUDA_VISIBLE_DEVICES="" GIT_OPTIONAL_LOCKS=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -c 0
py=../../../../R13A/env/twin/bin/python
for i in 0 1 42 17791; do
    t=$(mktemp tmp/diag.XXXXXX)
    PYTHONHASHSEED="$i" "$py" -B probe_text.py >"$t"
    if [[ -e "hashseed-$i.json" ]]; then
        cmp "hashseed-$i.json" "$t"
        rm -- "$t"
    else
        mv -- "$t" "hashseed-$i.json"
    fi
    cmp hashseed-0.json "hashseed-$i.json"
    sha256sum "hashseed-$i.json"
done
