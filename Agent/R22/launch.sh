#!/usr/bin/env bash
set -eu
source /home/jmguo/code/LooSkip/Agent/R22/env.sh
export CUDA_VISIBLE_DEVICES=''
sock="$R22/run/tmux.sock"
case "${1:-resume}" in
    resume) set -- ;;
    status) cat STATUS.json; exit 0 ;;
    check) exec "$PY" -B src/check22.py ;;
    formal)
        [[ "$#" == 2 && ( "$2" == Adaptive || "$2" == Shuffle ) ]] || exit 2
        "$PY" -B -c 'import release22; release22.verify(True)'
        set -- --formal "$2" ;;
    *) exit 2 ;;
esac
if test -e state/STOP; then echo "R22 paused by state/STOP"; exit 1; fi
if test -e checks/full_eval.json; then
    # A completed order cannot be downgraded to READY_FOR_EVAL or a single group.
    exec "$PY" -B - <<'PY'
from common22 import *
import after22 as hand
rec=read(hand.RECEIPT)
stamp=rec.pop('signature')
binding=hand.authorize()
check(stamp==sig(rec) and rec['monitor']==sha(hand.__file__) and rec['status']=='PASS'
      and all(rec.get(k)==v for k,v in binding.items()),'different R22 formal order')
check(rec['deployment']==hand.deploy_check() and rec['files']==fingerprint(hand.primary_files())
      and all(hand.inventory(g)==rec['inventory'][g] for g in hand.GROUPS),'changed R22 formal evidence')
print('R22 verified',rec['episodes'],'official episodes',stamp,'stage',read('STATUS.json')['stage'])
PY
fi
if ! tmux -S "$sock" has-session -t '=r22ctl' 2>/dev/null; then
    tmux -S "$sock" -f /dev/null new-session -d -s r22ctl -n gr1 -c "$R22" "exec bash run/supervise.sh $* >>logs/control.log 2>&1"
elif ! tmux -S "$sock" list-windows -t '=r22ctl' -F '#{window_name}' | grep -qx gr1; then
    tmux -S "$sock" new-window -d -t r22ctl -n gr1 -c "$R22" "exec bash run/supervise.sh $* >>logs/control.log 2>&1"
else
    echo "R22 supervisor already running"
fi
if [[ "$#" == 0 ]] && ! tmux -S "$sock" list-windows -t '=r22ctl' -F '#{window_name}' | grep -qx reviews; then
    tmux -S "$sock" new-window -d -t r22ctl -n reviews -c "$R22" 'source env.sh; export CUDA_VISIBLE_DEVICES=""; exec nice -n 18 "$PY" -B src/inspect22.py --follow >>logs/reviews.log 2>&1'
fi
if [[ "$#" == 0 && ! -f checks/ready.json ]]; then
    if ! tmux -S "$sock" list-windows -t '=r22ctl' -F '#{window_name}' | grep -qx loss; then
        tmux -S "$sock" new-window -d -t r22ctl -n loss -c "$R22" 'source env.sh; export CUDA_VISIBLE_DEVICES=""; exec nice -n 15 "$PY" -B src/losswatch22.py --follow >>logs/loss.log 2>&1'
    fi
    if ! tmux -S "$sock" list-windows -t '=r22ctl' -F '#{window_name}' | grep -qx ensure; then
        tmux -S "$sock" new-window -d -t r22ctl -n ensure -c "$R22" 'exec bash run/ensure.sh >>logs/ensure.log 2>&1'
    fi
fi
if [[ ! -f checks/full_eval.json ]] && ! tmux -S "$sock" list-windows -t '=r22ctl' -F '#{window_name}' | grep -qx capacity; then
    tmux -S "$sock" new-window -d -t r22ctl -n capacity -c "$R22" 'source env.sh; export CUDA_VISIBLE_DEVICES=""; exec nice -n 12 "$PY" -B src/dispatchstats22.py --follow >>logs/capacity.log 2>&1'
fi
tmux -S "$sock" list-panes -a -F '#{pane_pid} #{window_name}'
