#!/bin/bash
set -euo pipefail
source /home/jmguo/code/LooSkip/Agent/R13B/shared/env.sh "$1"
if flock -n run/ahead.lock true; then
    setsid -f nice -n 6 "$PY" -u "$OUT/shared/src/ahead13.py" </dev/null >>logs/ahead.log 2>&1
fi
