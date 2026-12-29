#!/bin/bash
set -euo pipefail
cd /home/jmguo/code/LooSkip/Agent/R21C
umask 077
exec 8>run/launch.lock
flock 8
if [[ -f DONE ]]; then sha256sum -c --quiet DONE; exit; fi
T=(tmux -S "$PWD/run/tmux.sock" -f /dev/null)
if ! "${T[@]}" has-session -t '=r21c' 2>/dev/null; then
 "${T[@]}" new-session -d -s r21c -c "$PWD" 'exec bash supervise.sh >>logs/control.log 2>&1' 8>&-
fi
"${T[@]}" list-panes -t r21c -F '#{pane_pid} #{pane_current_command}'
