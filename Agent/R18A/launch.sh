#!/usr/bin/env bash
set -Eeuo pipefail
export CUDA_VISIBLE_DEVICES=""
source /home/jmguo/code/LooSkip/Agent/R18A/env.sh
mkdir -p run logs tmp cache
exec 8>>run/launch.lock
flock 8
T=(tmux -S "$R/run/tmux.sock" -f /dev/null)
if ! "${T[@]}" has-session -t '=r18a' 2>/dev/null; then
    "${T[@]}" new-session -d -s r18a -n cpu -c "$R" 'exec /bin/bash ./run_all.sh >>logs/supervisor.log 2>&1' 8>&-
fi
"${T[@]}" list-panes -t r18a:cpu -F 'pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command}'
