#!/usr/bin/env bash
set -euo pipefail
source /home/jmguo/code/LooSkip/Agent/R13B/shared/env.sh robocasa_gr1
if flock -n run/pair.lock true; then
    setsid -f "$PY" -u "$D/src/gr1_pair.py" </dev/null >>"$D/logs/pair.log" 2>&1
fi
