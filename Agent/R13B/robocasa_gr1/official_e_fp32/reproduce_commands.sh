#!/usr/bin/env bash
set -euo pipefail
source /home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32/env.sh
case "${1:-inspect}" in
  inspect) cat run/baseline.json; if [ -f STATUS.json ]; then cat STATUS.json; fi ;;
  launch|resume)
    if ! flock -n run/controller.lock true; then echo 'GR1 E controller already running'; exit 0; fi
    if [ -f run/baseline.json ]; then
      "$PY" - <<'PY'
import json
s=json.load(open('run/baseline.json'))
if s.get('stage') in ('UNSTABLE','COMPLETE'):raise SystemExit(s['stage'])
PY
    fi
    setsid -f "$D/reproduce_commands.sh" controller </dev/null >>logs/controller.log 2>&1
    setsid -f "$D/monitor.sh" </dev/null >>logs/monitor.log 2>&1
    ;;
  controller)
    exec 9>run/controller.lock
    flock -n 9 || exit 0
    echo "$$" >run/controller.pid
    date -Is
    "$PY" -u "$D/eval/run.py" baseline --gpus 0,1,2,3,4,5,6,7 --services 16
    "$PY" -u "$D/eval/run.py" verify --verify-baseline
    ;;
  verify) exec "$PY" -u "$D/eval/run.py" verify --verify-baseline ;;
  *) echo 'inspect | launch | resume | verify'; exit 2;;
esac
