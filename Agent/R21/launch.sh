#!/bin/bash
set -Eeuo pipefail
umask 077
cd /home/jmguo/code/LooSkip/Agent/R21
exec 8>run/launch.lock
flock 8
if [[ -s DONE ]] && sha256sum -c --status DONE; then echo "$PWD/RETURN.md"; exit 0; fi
T=(tmux -S "$PWD/run/tmux.sock" -f /dev/null)
has_window() { "${T[@]}" list-windows -t r21 -F '#{window_name}' 2>/dev/null | grep -Fxq "$1"; }
cmd='exec /bin/bash run_all.sh >>logs/supervisor.log 2>&1'
if ! "${T[@]}" has-session -t '=r21' 2>/dev/null; then
    env -i HOME="$HOME" USER="$USER" SHELL=/bin/bash PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 "${T[@]}" new-session -d -s r21 -n libero -c "$PWD" "$cmd" 8>&-
elif ! has_window libero; then
    "${T[@]}" new-window -d -t r21 -n libero -c "$PWD" "$cmd" 8>&-
fi
if ! has_window audit; then
    "${T[@]}" new-window -d -t r21 -n audit -c "$PWD" 'exec /bin/bash run_monitor.sh >>logs/monitor.log 2>&1' 8>&-
fi
"${T[@]}" list-panes -t r21:libero -F 'pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command}'
