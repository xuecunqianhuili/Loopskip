#!/bin/bash
set -eu
cd /home/jmguo/code/LooSkip/Agent/R24
source env.sh
export CUDA_VISIBLE_DEVICES=''
S=$PWD/run/tmux.sock
case "${1:-resume}" in
status) cat STATUS.json; exit;;
resume|start) ;;
*) echo 'Usage ./launch.sh [start|resume|status]';exit 1;;
esac
if tmux -S "$S" has-session -t '=control24' 2>/dev/null; then cat STATUS.json; exit; fi
if test -f checks/dispatch_closed.json; then cat STATUS.json; exit; fi
touch state/formal-controller
tmux -S "$S" new-session -d -s control24 "cd $PWD && source env.sh && export CUDA_VISIBLE_DEVICES='' && exec $PY -B src/control24.py >>logs/control.log 2>&1"
if ! tmux -S "$S" has-session -t '=watch24' 2>/dev/null; then
    tmux -S "$S" new-session -d -s watch24 "cd $PWD && source env.sh && export CUDA_VISIBLE_DEVICES='' && exec $PY -B src/watch24.py >>logs/watch.log 2>&1"
fi
