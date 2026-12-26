#!/usr/bin/env bash
set -eu
cd /home/jmguo/code/LooSkip/Agent/R18B
cat STATUS.json
tmux -S "$PWD/run/tmux.sock" list-panes -t r18b:night -F 'pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command}' 2>/dev/null || true
