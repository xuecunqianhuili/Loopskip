#!/usr/bin/env bash
# CPU only. Default prepares and verifies the training index. The frame cache
# requires an explicit build invocation and does not participate in G0.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OUT="$PWD" HOME="$PWD/home" TMPDIR="$PWD/tmp" TEMP="$PWD/tmp" TMP="$PWD/tmp" \
  HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache" PIP_CACHE_DIR="$PWD/cache/pip" \
  MPLCONFIGDIR="$PWD/cache/mpl" PYTHONPYCACHEPREFIX="$PWD/cache/pyc" TORCH_HOME="$PWD/cache/torch" \
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES='' \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  GIT_OPTIONAL_LOCKS=0 HF_HUB_OFFLINE=1
unset PYTHONOPTIMIZE PYTHONPATH
mkdir -p home tmp cache/{hf,pip,mpl,torch} plans data checks logs run review
PY=/home/jmguo/miniconda3/envs/loopskip/bin/python
case "${1:-prepare}" in
 prepare)
    exec 9>>run/prepare.lock
    flock 9
    for script in twin_index twin_rows twin_video twin_g0 twin_coordinates twin_strata; do
        nice -n 5 "$PY" -u "src/$script.py" 2>&1 | tee -a logs/prepare.log
    done
    ;;
 inspect|probe|build)
    "$PY" -u src/domain_cache.py "$@" 2>&1 | tee -a "logs/frame_$1.log"
    ;;
 *)
    echo "Use prepare, inspect, probe or build [--threads N] [--limit episodes] [--first step]" >&2
    exit 2;;
esac
