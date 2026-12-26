#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
umask 077
source env.sh
if [[ -e plans/scope_1900.json ]]; then source src/revised.sh "$@"; exit 0; fi
case "${1:-inspect}" in
  inspect)
    "$EASY" src/monitor14.py
    nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu,temperature.gpu --format=csv
    ;;
  resume)
    if flock -n runtime/master.lock true && flock -n runtime/resume.lock true && [[ ! -f checks/acceptance.json ]]; then
        nohup setsid "$EASY" src/keeper.py >> logs/keeper.log 2>&1 </dev/null &
        printf 'resume pid %s\n' "$!"
    else
        "$EASY" src/monitor14.py
    fi
    ;;
  verify)
    exec 9>runtime/verify.lock
    flock -n 9
    "$EASY" -c 'from status14 import *; write(D/"runtime/verify_start.json",dict(time=time.time()))'
    "$EASY" src/preflight.py
    "$EASY" src/seal.py
    "$EASY" src/pathcheck.py
    "$EASY" src/resume14.py validate
    "$EASY" src/rev_stats.py --verify
    "$EASY" src/bench_verify.py
    "$EASY" src/acceptance.py
    "$EASY" src/report.py
    ;;
  report) "$EASY" src/report.py ;;
  fresh) "$EASY" src/fresh.py "${2:?unique run name required}" ;;
  *) echo 'usage: bash reproduce_commands.sh inspect|resume|verify|report|fresh NAME' >&2; exit 2 ;;
esac
