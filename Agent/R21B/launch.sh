#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /home/jmguo/code/LooSkip/Agent/R21B
source env.sh
exec 8>run/launch.lock
flock 8
if [[ -e DONE ]] && sha256sum -c --status DONE; then echo 'R21B verified';exit;fi
T=(tmux -S "$PWD/run/tmux.sock" -f /dev/null)
if [[ -s plans/deployment.json && -s checks/repeat.json ]]; then
 if ! "${T[@]}" has-session -t '=r21b' 2>/dev/null; then
  "${T[@]}" new-session -d -s r21b -n fair -c "$PWD" 'exec bash fair.sh >>logs/fair.log 2>&1' 8>&-
 elif ! "${T[@]}" list-windows -t r21b -F '#{window_name}'|grep -Fxq fair; then
  "${T[@]}" new-window -d -t r21b -n fair -c "$PWD" 'exec bash fair.sh >>logs/fair.log 2>&1' 8>&-
 fi
 "${T[@]}" list-panes -t r21b:fair -F '#{pane_pid} #{pane_current_command}'
else
 echo "No signed formal package. Inspect the immutable R21B records before recovery." >&2
 exit 2
fi
if ! "${T[@]}" list-windows -t r21b -F '#{window_name}'|grep -Fxq audit; then
 "${T[@]}" new-window -d -t r21b -n audit -c "$PWD" 'source env.sh; exec nice -n 15 "$EASY" -u src/inspectb.py --watch >>logs/monitor.log 2>&1' 8>&-
fi
if ! "${T[@]}" list-windows -t r21b -F '#{window_name}'|grep -Fxq deadline; then
 "${T[@]}" new-window -d -t r21b -n deadline -c "$PWD" 'source env.sh; exec nice -n 15 "$EASY" -u src/deadlineb.py >>logs/deadline.log 2>&1' 8>&-
fi
if test -s run/incumbent.json && ! test -e run/finish_shard && ! test -e checks/independent_formal.json && ! "${T[@]}" list-windows -t r21b -F '#{window_name}'|grep -Fxq shard; then
 if ! compgen -G 'recordings/Shuffle/wave_*.json' >/dev/null && "$EASY" -c 'import json,os; a=json.load(open("run/incumbent.json")); assert not os.path.exists("/proc/%s"%a["owner"])' 2>/dev/null; then
  "${T[@]}" new-window -d -t r21b -n shard -c "$PWD" 'exec bash shard.sh >>logs/shard.log 2>&1' 8>&-
 fi
fi
