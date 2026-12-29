#!/bin/bash
source "$(dirname "$0")/env.sh"
if test "${1:-}" = status; then cat STATUS.json; exit; fi
if test "${1:-}" = audit; then exec "$PY" -B src/audit20.py; fi
nohup setsid "$PY" -Bu src/guardian20.py >>logs/guardian.log 2>&1 </dev/null &
echo "R20 launch $!"
