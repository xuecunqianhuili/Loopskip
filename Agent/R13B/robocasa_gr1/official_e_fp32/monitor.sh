#!/usr/bin/env bash
set -euo pipefail
source /home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32/env.sh
for attempt in {1..24}; do
    if "$PY" -c 'import json,sys; x=json.load(open("run/baseline.json")); sys.exit(x.get("stage")=="PRECHECK" or x.get("sig")!=json.load(open("run/eval_E.json"))["sig"])' && flock -n run/monitor.lock true; then
        exec "$PY" -u "$D/monitor.py"
    fi
    sleep 5
done
