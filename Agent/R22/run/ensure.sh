#!/bin/bash
# Stand by only during collection and engineering. A running control lock wins.
source /home/jmguo/code/LooSkip/Agent/R22/env.sh
export CUDA_VISIBLE_DEVICES=''
exec 9>state/ensure.lock
flock -n 9 || exit 0
while ! test -e checks/ready.json && ! test -e state/STOP; do
    if ! tmux -S "$R22/run/tmux.sock" list-windows -t '=r22ctl' -F '#{window_name}' | grep -qx gr1; then
        if "$PY" -B - <<'PY'
from common22 import *
s=get('STATUS.json')
p=get('state/transfer.json')
if p and birth(p['target'][0])==p['target'][1]:sys.exit(1)
if s.get('formal') or s.get('ready_for_eval') or s.get('stage')=='paused':sys.exit(1)
with lock('guardian') as g,lock('control') as c:
    if not (g and c):sys.exit(1)
PY
        then
            bash launch.sh resume
        fi
    fi
    sleep 15
done
