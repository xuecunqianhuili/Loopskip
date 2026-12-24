#!/bin/bash
set -e
cd "$(dirname "$0")"
gpu=${1:?CUDA ordinal};shift
[[ "$gpu" =~ ^[0-5]$ && "$#" -gt 0 ]]
for job in "$@";do [[ "$job" =~ ^(j32|j8|act8|fast8)$ ]];done
if [[ "${FULL_INSIDE-0}" == 1 ]];then
    log="$PWD/logs/worker_${gpu}_$(date +%s).log"
    names=("$@")
    source env.sh "$gpu" "$gpu"
    exec python -u "$R/pipeline.py" "${names[@]}" >>"$log" 2>&1
fi
[[ -s raw/smoke_${gpu}.json ]]
tmux new-session -d -s "FullEval_$gpu" -c "$PWD" "FULL_INSIDE=1 bash resident.sh $gpu $*"
