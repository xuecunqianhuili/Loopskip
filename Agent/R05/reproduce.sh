#!/bin/bash
# Full original dispatch after hardware checks: bash launch.sh A, then B ... I
# (each after the prior controller exit and audit). H alone needed a same-plan
# restart via bash launch.sh H, with variants/__init__.py for telemetry only.
set -eo pipefail
cd "$(dirname "$0")"
root="$PWD"
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1
case "${1:-help}" in
    hashes) exec python archive.py verify ;;
    audit) source env.sh ""; exec python -u "$R/audit.py" all ;;
    best|dry-run) name=C ;;
    replay) name="${2:?Group A-I}" ;;
    *) echo 'bash reproduce.sh best | dry-run | replay A-I | hashes | audit'; exit 2 ;;
esac
[[ "$name" =~ ^[A-I]$ ]]
if tmux has-session -t '=LoopSkip_R05' 2>/dev/null; then echo 'Existing R05 is active'; exit 1; fi
python freeze.py "$name"
tmp=$(mktemp -d "$(dirname "$root")/R05_replay_${name}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "$tmp"
if [[ "$1" == dry-run ]]; then
    trap '[[ "$tmp" == "$(dirname "$root")"/R05_replay_C_* ]] && rm -rf -- "$tmp"' EXIT
fi
mkdir -p "$tmp"/{logs,raw,results,recordings,plans}
cp -a *.py *.sh work variants history.json "$tmp/"
cp raw/devices.json raw/harness_dependencies.json "$tmp/raw/"
cd "$tmp"
sed -i "s|$root/work/|$tmp/work/|g" work/outputs/libero_config/config.yaml
(source env.sh ""; PYTHONPATH="" python "$R/environment.py"; python "$R/runtime_deps.py")
python weights.py
if [[ "$1" != dry-run ]]; then
    python egl_uuid.py >raw/now.json
    python -c "import json; assert json.load(open('raw/devices.json'))==json.load(open('raw/now.json'))"
    for g in {0..6}; do
        if (source env.sh "$g" && python "$R/reboot_probe.py") >"logs/reboot_$g.log" 2>&1; then
            cp "raw/reboot_$g.json" "raw/smoke_$g.json"
        else
            echo "Disabled physical device $g"
            touch "raw/disabled_$g"
        fi
    done
fi
python freeze.py "$name"
python - "$root" "$name" <<'PY'
import sys,json,pathlib
from audit import load_plan,R
p,_,_=load_plan(R,sys.argv[2])
base=json.loads((pathlib.Path(sys.argv[1])/f'plans/{sys.argv[2]}.json').read_text())
for obj in (base,p):
    obj.pop('created')
    for j in obj['tasks']:j.pop('eval_id')
    obj['source_files'].pop('work/outputs/libero_config/config.yaml')
    a=obj['argv'];a[a.index('--out')+1]='REPLAY'
assert p==base
print('Reproduction plan verified, independent task ids and output paths.')
PY
if [[ "$1" == dry-run ]]; then exit 0; fi
bash launch.sh "$name"
while true; do
    tmux wait-for "R05_${name}_tick"
    rc=$(python -c 'import json;print(json.load(open("raw/current.json")).get("exit_code","waiting"))')
    if [[ "$rc" == waiting ]]; then tail -1 logs/health.jsonl; continue; fi
    if [[ "$rc" != 0 ]]; then echo "Inspect $tmp and resume only incomplete items"; exit "$rc"; fi
    break
done
(source env.sh ""; cd "$R"; python -u - "$name" <<'PY'
from audit import checked,save
import sys
info,entries,tasks,episodes=checked(sys.argv[1])
save('runs.csv',[info['master']]); save('tasks.csv',tasks);save('raw_index.csv',entries)
PY
)
echo "$tmp/runs.csv"
