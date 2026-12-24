#!/bin/bash
set -e
cd "$(dirname "$0")"
if tmux has-session -t '=LooSkip_R03_comp' 2>/dev/null;then echo "session active";exit 1;fi
flock -n raw/supervisor.lock true
flock -n raw/controller.lock true
python freeze.py
python - <<'PY'
from evaluator import *
assert not (R/'results/comp/summary.json').exists()
assert any(not taskfile('comp',j['suite'],j['task']).exists() for j in plan('comp')['tasks'])
assert (R/'raw/pre32.json').exists()
for p in list(BASE.rglob('*.lock'))+list((R/'raw').glob('resident_*.lock')):
    assert acquire(p),p
PY
cards=()
for g in 3 7 0 1 2 4 5 6; do
    if [[ -s raw/smoke_$g.json ]];then cards+=("$g");fi
done
[[ ${#cards[@]} -gt 0 ]]
tmux new-session -d -s LooSkip_R03_comp -c "$PWD" "python -u supervise.py ${cards[*]} >>logs/supervisor.log 2>&1; rc=\$?; echo \$rc >>logs/supervisor.rc; tmux wait-for -S R03_comp_finished; exit \$rc"
