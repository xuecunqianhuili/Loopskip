#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
R=/home/jmguo/code/LooSkip/Agent/R18B
cd "$R"
mkdir -p logs run checks plans checkpoints weights results review src
test -x "$R/run_all.sh"
exec 8>run/launch.lock
flock 8
if [[ -s DONE ]] && sha256sum -c --status DONE; then echo "$R/RETURN.md"; exit 0; fi
S="$R/run/tmux.sock"
T=(tmux -S "$S" -f /dev/null)
if ! "${T[@]}" has-session -t '=r18b' 2>/dev/null; then
    env -i HOME="$HOME" USER="$USER" SHELL=/bin/bash PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 "${T[@]}" new-session -d -s r18b -n night -c "$R"     'exec /bin/bash ./run_all.sh >>logs/supervisor.log 2>&1' 8>&-
fi
"${T[@]}" list-panes -t r18b:night -F 'pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command}'
