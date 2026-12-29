#!/bin/bash
set -euo pipefail
cd /home/jmguo/code/LooSkip/Agent/R24
source env.sh
export CUDA_VISIBLE_DEVICES=''
mode=${1:-verify}
case "$mode" in
  publish) flag=(--write); test -s checks/dispatch_closed.json ;;
  verify) flag=() ;;
  *) echo 'Usage ./verify.sh [verify|publish]';exit 1;;
esac
"$PY" -B src/branch24.py --verify
"$PY" -B src/audit24.py --workers 4 --complete "${flag[@]}"
if test "$mode" = publish; then
    t=$(mktemp checks/.graph.XXXXXXXX)
    "$PY" -B src/checkgraphs24.py --complete > "$t"
    mv "$t" checks/graphaudit.json
else
    "$PY" -B src/checkgraphs24.py --complete | cmp checks/graphaudit.json -
fi
"$PY" -B src/stats24.py "${flag[@]}"
"$PY" -B src/reconcile24.py "${flag[@]}"
"$PY" -B src/metrics24.py "${flag[@]}"
if test "$mode" = verify; then
    "$PY" -B src/report24.py --verify
fi
