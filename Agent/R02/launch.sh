#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
name=R02-1797348145
if [[ "$1" == --inside ]]; then
    source ./env.sh
    exec nice -n 12 python -u "$R/scheduler.py" >>"$R/raw/logs/control.log" 2>&1
fi
[[ $(date +%s) -lt 1797378300 ]] || { echo 'R02 compute window closed';exit 2; }
if tmux has-session -t "=$name" 2>/dev/null; then echo "$name active";exit 0; fi
tmux new-session -d -s "$name" -c "$PWD" "bash ./launch.sh --inside"
