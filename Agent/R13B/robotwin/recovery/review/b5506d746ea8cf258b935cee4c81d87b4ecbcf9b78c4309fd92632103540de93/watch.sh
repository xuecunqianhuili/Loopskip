#!/usr/bin/env bash
set -euo pipefail
source /home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/env.sh
for attempt in {1..90}; do
    if [[ -s run/eval_F.json ]] && flock -n run/monitor.lock true && "$PY" - <<'PY'
import os,json
s=json.load(open('run/eval.json'))
assert s.get('sig')==json.load(open('run/eval_F.json'))['sig']
assert s.get('stage') in ['WAITING','RUNNING'] and os.path.isdir('/proc/'+str(s['pid']))
PY
    then exec "$PY" -u "$D/monitor.py"; fi
    sleep 3
done
