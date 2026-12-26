#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p run logs home tmp cache
export OUT="$PWD" HOME="$PWD/home" TMPDIR="$PWD/tmp" TEMP="$PWD/tmp" TMP="$PWD/tmp" \
  HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache" PIP_CACHE_DIR="$PWD/cache/pip" \
  MPLCONFIGDIR="$PWD/cache/mpl" TORCH_HOME="$PWD/cache/torch" \
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES='' \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  GIT_OPTIONAL_LOCKS=0 HF_HUB_OFFLINE=1
unset PYTHONOPTIMIZE PYTHONPATH
PY=/home/jmguo/miniconda3/envs/loopskip/bin/python
exec 9>>run/frame_launch.lock
flock 9
if ! flock -n run/frame_cache.lock true; then
    echo "Frame cache already locked"; exit 0
fi
if [[ -s run/frame_cache.pid ]]; then
    old=$(cat run/frame_cache.pid)
    if [[ "$old" =~ ^[0-9]+$ ]] && [[ -r "/proc/$old/cmdline" ]] && grep -azFq 'src/domain_cache.py' "/proc/$old/cmdline"; then
        echo "Frame cache process $old already running"; exit 0
    fi
fi
nohup setsid nice -n 6 "$PY" -u src/domain_cache.py build --threads 2 --first 0 </dev/null >>logs/frame_build.log 2>&1 9>&- &
pid=$!
printf '%s\n' "$pid" >"run/frame_cache.pid.$pid"
mv "run/frame_cache.pid.$pid" run/frame_cache.pid
printf 'Started frame cache PID %s\n' "$pid"
