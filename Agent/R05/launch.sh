#!/bin/bash
set -e
cd "$(dirname "$0")"
name=$1
[[ "$name" =~ ^[A-Z][a-zA-Z0-9_]*$ ]]
if tmux has-session -t '=LoopSkip_R05' 2>/dev/null; then echo 'R05 already running';exit 1;fi
flock -n raw/controller.lock true
flock -n raw/supervisor.lock true
python freeze.py "$name"
python - "$name" <<'PY'
from evaluator import *
name=sys.argv[1]
assert not (R/f'raw/audit_{name}.json').exists()
assert not any(m.get('name')==name and m.get('exit_code')==0 for m in map(read,(R/'raw').glob('run_*.json')))
for f in list(BASE.rglob('*.lock'))+list((R/'raw').glob('resident_*.lock')):assert acquire(f),f
PY
cards=()
for g in {0..6};do if [[ -s raw/smoke_$g.json && ! -e raw/disabled_$g ]];then cards+=("$g");fi;done
[[ ${#cards[@]} -ge 1 ]]
if [[ ! -s raw/check_$name.json ]];then
    (source env.sh "${cards[0]}"; python -u "$R/precheck.py" "$name") >"logs/check_$name.log" 2>&1 || { tail -35 "logs/check_$name.log"; exit 1; }
fi
test -s raw/check_$name.json
tmux new-session -d -s LoopSkip_R05 -c "$PWD" "nice -n 5 python -u supervise.py $name ${cards[*]} >>logs/supervisor.log 2>&1; rc=\$?; echo \$rc >>logs/$name.rc; tmux wait-for -S R05_${name}_tick; exit \$rc"
