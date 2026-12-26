#!/usr/bin/env bash
# Native GR1 CPU preparation. The optional RGB cache is independent of G0.
set -euo pipefail
mode=${1:-data}
script=$(realpath -- "${BASH_SOURCE[0]}")
domain=$(dirname "$(dirname "$script")")
case "$mode" in data|index|frames|verify) ;; *) echo 'prepare.sh [index|data|frames|verify]' >&2; exit 2;; esac
source "$domain/../shared/env.sh" robocasa_gr1
export CUDA_VISIBLE_DEVICES='' PYTHONOPTIMIZE=0
[[ "$domain" == "$D" ]] || exit 2
mkdir -p run checks tmp logs cache data review plans
check_sources() {
    sha256sum --check --status review/sources.sha256
}
join_or_launch() (
    exec 8>&- 9>&-
    local script=$1 lock=$2 receipt=$3 priority=${4:-0}
    if flock -n "run/$lock.lock" true; then
        nice -n "$priority" "$PY" -u "src/gr1_$script.py" >> "logs/gr1_$script.log" 2>&1
    else
        printf '%s joined %s\n' "$(date -u)" "$script"
        flock -x "run/$lock.lock" true
    fi
    [[ -s "$receipt" ]] || { echo "$script failed, see logs/gr1_$script.log" >&2; return 1; }
)
if [[ "$mode" == "frames" ]]; then
    check_sources
    [[ -s plans/windows.npy && -s plans/schedule.json ]]
    exec 8>run/frames_prepare.lock
    flock -n 8 || { flock 8; [[ -s checks/framecache.json && -s checks/framecache_samples.json ]]; exit; }
    join_or_launch cache_test cache_test checks/framecache_samples.json 10 &
    testjob=$!
    join_or_launch frames framecache checks/framecache.json 10
    wait "$testjob"
    exit 0
fi
if [[ "$mode" == "verify" ]]; then
    check_sources
    exec "$PY" -u src/gr1_verify.py
fi
exec 9>run/prepare.lock
flock -n 9 || { flock 9; [[ -s checks/g0_data.json || "$mode" == index ]]; exit; }
"$PY" -u src/gr1_meta.py >> logs/gr1_meta.log 2>&1
"$PY" -u src/gr1_tree.py >> logs/gr1_tree.log 2>&1
check_sources
"$PY" -u src/gr1_index.py >> logs/gr1_index.log 2>&1
sha256sum --check --status review/plan_inputs.sha256
[[ "$mode" == index ]] && exit 0
if [[ -s checks/g0_data.json ]] && "$PY" -u src/gr1_verify.py; then
    exit 0
fi
join_or_launch pull data checks/corpus_sha.json &
download=$!
if [[ ! -s checks/g0_samples.json ]];then
    join_or_launch samples samples checks/g0_samples.json &
    samples=$!
fi
join_or_launch audit audit checks/g0_data.json &
audit=$!
wait "$download"
if [[ -n "${samples:-}" ]]; then wait "$samples"; fi
wait "$audit"
"$PY" -u src/gr1_verify.py
