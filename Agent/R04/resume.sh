#!/bin/bash
set -e
cd "$(dirname "$0")"
if tmux has-session -t '=LooSkip_R04' 2>/dev/null;then echo "R04 running";exit 1;fi
flock -n raw/supervisor.lock true
flock -n raw/controller.lock true
python - <<'PY'
from evaluator import *
for p in list(BASE.rglob('*.lock'))+list((R/'raw').glob('resident_*.lock')):
    assert acquire(p),p
PY
tmux new-session -d -s LooSkip_R04 -c "$PWD" "nice -n 5 bash pipeline.sh >>logs/supervisor.log 2>&1; rc=\$?; echo \$rc >>logs/supervisor.rc; tmux wait-for -S R04_END; exit \$rc"
