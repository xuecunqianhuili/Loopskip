#!/bin/bash
set -e
cd "$(dirname "$0")"
base="$PWD"
# Skip completed stages on recovery. No thresholding or exclusion of timeout failures.
phase(){
    local k="$1"; shift
    if [[ ! -s raw/$k.done ]]; then
        if [[ "$k" == E* ]]; then python freeze.py "$k";fi
        python -u supervise.py "$k" "$@"
        date +%s >"raw/$k.done"
        tmux wait-for -S "R04_$k"
    fi
}
verify(){
    if [[ ! -s raw/audit_$1.json ]];then
       (id=$1; source "$base/env.sh" ""; python "$base/audit.py" "$id")
    fi
}
verify P1
phase train 0 1 2 3 4 5 6 7
phase router 0 1 2 3 4 5 6 7
for k in E1 E2 E3;do
    phase "$k" 0 1 2 3 4 5 6
    verify "$k"
done
(source "$base/env.sh" ""; python "$base/audit.py" all)
