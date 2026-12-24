#!/bin/bash
# Run from anywhere on this host. The default subcommand never submits a job.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
mode=${1:-monitor}
shift || :
case "$mode" in
  monitor) python monitor.py; tmux ls | grep '^FullEval_' || : ;;
  hashes) (cd ../..;sha256sum -c "$root/raw/weights.sha256")
          awk '{print $2"  plans/"$1".json"}' raw/plan.sha256 | sha256sum -c - ;;
  imports) set +u;source env.sh "" 0;python -m loopskip.wam.eval_libero --help ;;
  inspect|verify)
    name=${1:?choose j32 j8 act8 fast8}
    [[ "$name" =~ ^(j32|j8|act8|fast8)$ ]]
    args=("$name")
    if [[ "$mode" == inspect ]] || [[ -f raw/stop_$name && ! -f results/$name/summary.json ]];then args+=(--partial);fi
    set +u;source env.sh "" 0
    exec python -u "$R/verify.py" "${args[@]}" ;;
  finalize)
    name=${1:?choose j32 j8 act8 fast8}
    [[ "$name" =~ ^(j32|j8|act8|fast8)$ ]]
    bash finish.sh "$name";python report.py ;;
  smoke)
    gpu=${1:?current CUDA ordinal 0 through 5}
    [[ "$gpu" =~ ^[0-5]$ && ! -e raw/smoke_$gpu.json ]]
    ! tmux has-session -t "=FullEval_$gpu" 2>/dev/null || exit 1
    bash retry_smoke.sh "$gpu" ;;
  resume)
    # Resume existing independent SQLite queues only. Require dead leases on the worker 
    # and check the recorded mapping again via cuda_pci before torch creates a context.
    gpu=${1:?CUDA ordinal}; name=${2:?config}
    [[ "$gpu" =~ ^[0-5]$ && "$name" =~ ^(j32|j8|act8|fast8)$ ]]
    [[ -s raw/smoke_$gpu.json && ! -e raw/close && ! -e raw/finish && ! -e raw/${name}_verified.json && ! -e raw/stop_$name ]]
    if [[ "$name" == act8 || "$name" == fast8 ]];then [[ -e raw/admit_$name.json ]];fi
    if tmux has-session -t "=FullEval_$gpu" 2>/dev/null;then echo "resident already live";exit 1;fi
    flock -n "raw/resident_$gpu.lock" true
    bash reproduce.sh hashes
    (set +u;source env.sh "$gpu" "$gpu"; timeout -k 10 360 python -c 'from devices import *; p=cuda_pci();ref=json.loads((R/"raw"/("smoke_"+os.environ["CUDA_VISIBLE_DEVICES"]+".json")).read_text());assert p==ref["pci"] and physical(p)==ref["physical"]<7')
    python monitor.py
    if ! tmux has-session -t '=FullEval_audit' 2>/dev/null;then tmux new-session -d -s FullEval_audit -c "$root" 'python -u progress.py --watch >>logs/watch.log 2>&1';fi
    bash resident.sh "$gpu" "$name" ;;
  report) python report.py ;;
  *) echo "monitor | hashes | imports | inspect NAME | verify NAME | finalize NAME | smoke ORDINAL | resume ORDINAL NAME | report";exit 2;;
esac
# Original startup sequence, preserved as comments to avoid reissuing the plan.
# tmux new-session -d -s FullEval_audit 'python -u progress.py --watch >>logs/watch.log 2>&1'
# bash start.sh 0 j32 j8
# bash resident.sh 1 j32 j8 act8 fast8
# tmux new-session -d -s FullEval_expand 'python -u expand.py >>logs/expand.log 2>&1'
# tmux new-session -d -s FullEval_adjudicate 'python -u adjudicate.py >>logs/adjudicate.log 2>&1'
# resident.sh only enables act8 / fast8 after the signed local audit gate.
# Do not run freeze.py against an occupied plan or start any historical controller.
