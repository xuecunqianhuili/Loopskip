#!/usr/bin/env bash
# All outputs and caches belong to A. Workers are launched only by the lease holder.
set -eu
if test -e "$(dirname "$0")/v2/control/scope.json"; then exec bash "$(dirname "$0")/v2/reproduce_commands.sh" "$@"; fi
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
case "${1:-inspect}" in
inspect) cat STATUS.json ;;
resume)
    if test -e DONE.json; then cat DONE.json; exit 0; fi
    if ! flock -n control/supervisor.lock true; then
        echo "R19A supervisor active, pid $(cat control/supervisor.pid)"
        touch control/wake
        exit 0
    fi
    touch control/enabled
    nohup setsid "$PY" -Bu src/supervisor.py </dev/null >>logs/supervisor.log 2>&1 &
    echo "R19A supervisor launch $!"
    ;;
verify) "$PY" -Bu src/test_dev200.py && "$PY" -Bu src/inventory.py && "$PY" -Bu src/verify19.py ;;
audit)
    ( source libero/env.sh; "$EASY" -Bu libero/audit19lib.py )
    bash gr1_render/audit.sh check
    "$PY" -Bu robotwin/protocol.py
    ;;
cpu)
    ( source libero/env.sh; "$EASY" -Bu src/libgate.py --cpu )
    bash robotwin/cpu/run.sh robotwin
    bash robotwin/cpu/run.sh robocasa_gr1
    "$PY" -Bu src/verify19.py
    ;;
test)
    "$PY" -Bu src/test_dev200.py
    ( source libero/env.sh; "$EASY" -Bu libero/test_worker.py; "$EASY" -Bu latency/bench19.py libero --check-inputs )
    ( cd robotwin; "$PY" -Bu test_protocol.py )
    ( cd latency; source test_env.sh; "$PY" -Bu test_bench.py )
    ( cd analysis19; "$PY" -Bu test_stats19.py )
    "$PY" -Bu src/verify19.py
    ;;
wake) touch control/wake ;;
*) echo "inspect | resume | wake | verify | audit | cpu | test" >&2; exit 2 ;;
esac
