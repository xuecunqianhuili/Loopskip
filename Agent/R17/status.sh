#!/usr/bin/env bash
set -eu
cd /home/jmguo/code/LooSkip/Agent/R17
cat STATUS.json
if [[ -S run/tmux.sock ]];then tmux -S "$PWD/run/tmux.sock" list-panes -t r17:night -F 'pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command}' || true;fi
