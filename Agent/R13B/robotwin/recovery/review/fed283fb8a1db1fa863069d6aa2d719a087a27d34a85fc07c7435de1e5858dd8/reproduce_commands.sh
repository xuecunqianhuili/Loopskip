#!/usr/bin/env bash
set -euo pipefail
source /home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/env_stream.sh
case "${1:-inspect}" in
  inspect) if [[ -f STATUS.json ]]; then cat STATUS.json; else cat run/eval.json; fi ;;
  launch|resume|eval)
    if ! flock -n run/controller.lock true; then echo 'Twin controller is active'; exit 0; fi
    if [[ -e run/eval.json ]]; then
      "$PY" -c 'import json; s=json.load(open("run/eval.json")); assert s["stage"] not in ("UNSTABLE","COMPLETE"),s["stage"]'
    fi
    setsid -f "$D/reproduce_commands.sh" controller </dev/null >>logs/controller.log 2>&1
    ;;
  controller)
    exec 9>run/controller.lock
    flock -n 9 || exit 0
    echo "$$" >run/controller.pid
    date -Is
    setsid -f "$D/watch.sh" </dev/null >>logs/monitor.log 2>&1 9>&-
    "$PY" -u "$D/eval_stream/run.py" eval --gpus 0,1,2,3,4,5,6,7 --services 16
    "$PY" -u "$D/eval_stream/run.py" verify
    ;;
  verify) exec "$PY" -u "$D/eval_stream/run.py" verify ;;
  *) echo 'inspect | resume | eval | verify'; exit 2 ;;
esac
