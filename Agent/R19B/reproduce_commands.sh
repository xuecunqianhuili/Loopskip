#!/bin/bash
# Run from any directory. Every GPU entry goes through the one R19B controller.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
action=${1:-status}
domain=${2:-both}
source ./env.sh control
case "$domain" in
    both) domains=(robocasa_gr1 robotwin) ;;
    robotwin|robocasa_gr1) domains=("$domain") ;;
    *) echo 'unknown domain' >&2; exit 2 ;;
esac
case "$action" in
    resume)
        if flock -n control/controller.lock true; then
            nohup setsid "$PY" -B -u src/daemon19.py >>logs/controller.log 2>&1 </dev/null &
            sleep 2
        fi
        "$PY" -B -c 'from base19 import *; p=owner(CONTROL/"controller.lock",held()); assert p and "daemon19.py" in proc(p); print("R19B controller PID",p)'
        ;;
    status)
        if [ "$domain" = both ]; then cat RETURN.md; else cat "$domain/RETURN.md"; fi
        ;;
    verify|summary|inspect|recheck|test)
        for d in "${domains[@]}"; do
            (
                source ./env.sh "$d"
                export CUDA_VISIBLE_DEVICES=''
                case "$action" in
                    inspect) for model in F10850 F3; do "$PY" -B src/eval19.py inspect "$d" "$model"; done ;;
                    summary) "$PY" -B src/stats19.py "$d" --fresh > /dev/null; cat "$d/review/evaluation.md" ;;
                    verify) "$PY" -B src/plan19.py --verify "$d"; "$PY" -B src/audit19.py verify; "$PY" -B src/stats19.py "$d" --fresh > /dev/null ;;
                    recheck) "$PY" -B src/preflight19.py; "$PY" -B src/extra19.py --audit ;;
                    test) "$PY" -B src/test19.py; "$PY" -B src/stats19.py "$d" --self-test ;;
                esac
            )
        done
        ;;
    *) echo 'usage: ./reproduce_commands.sh {status|inspect|verify|recheck|test|resume|summary} [both|robocasa_gr1|robotwin]' >&2;exit 2;;
esac
