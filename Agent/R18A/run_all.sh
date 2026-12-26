#!/usr/bin/env bash
set -Eeuo pipefail
export CUDA_VISIBLE_DEVICES=""
source /home/jmguo/code/LooSkip/Agent/R18A/env.sh
if [[ ${1:-} == --verify ]]; then
    test -f DONE
    exec 9<run/analysis.lock
    flock --shared 9
elif [[ $# -eq 0 ]]; then
    mkdir -p run logs tmp cache results checks plans
    exec 9>>run/analysis.lock
    flock --nonblock 9 || { echo "R18A active"; exit 0; }
else
    exit 64
fi
for step in signature18 section2 join18 prefix18 events18 dev18 report18 verify18; do
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$step"
    "$EASY" -B -u "src/$step.py" "$@"
done
