#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
case "${1:-inspect}" in
inspect) cat STATUS.json ;;
resume)
 if test -f DONE.json; then cat DONE.json; exit 0; fi
 test -e control/FRESH_ACTIVE.json && test -e gr1_fresh/control/RELEASE.json
 if ! flock -n control/supervisor.lock true;then echo "v2 running $(cat control/supervisor.pid)"; touch control/wake;exit 0;fi
 nohup setsid "$PY" -Bu src/supervisor.py </dev/null >>logs/supervisor.log 2>&1 & echo "A v2 $!" ;;
wake) touch control/wake ;;
archive) "$PY" -Bu src/verify19.py ;;
closure)
 source gr1_fresh/env.sh
 "$PY" -Bu src/closure_audit19.py ;;
verify|audit|test)
 source gr1_fresh/env.sh
 "$PY" -Bu src/verify19.py
 "$PY" -Bu src/textaudit19.py
 "$PY" -Bu ../robocasa_gr1/stability/fresh_pose19.py --full ;;
window)
 source gr1_fresh/env.sh
 "$PY" -Bu src/window19.py ;;
history) tail -n 8 logs/supervisor.log; ls -l control/running/ gr1_fresh/control/blocked/ ;;
*) echo 'inspect | resume | wake | verify | closure | test | window | archive | history';exit 2 ;;
esac
