#!/bin/bash
set -e
cd /home/jmguo/code/LooSkip/Agent/R21
tmux -S "$PWD/run/tmux.sock" list-panes -t r21:libero -F 'pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command}' 2>/dev/null || true
cat STATUS.json
tail -n 6 logs/supervisor.log
