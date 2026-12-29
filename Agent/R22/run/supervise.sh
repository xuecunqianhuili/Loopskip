#!/usr/bin/env bash
source /home/jmguo/code/LooSkip/Agent/R22/env.sh
export CUDA_VISIBLE_DEVICES=''
exec 8>state/guardian.lock
flock -n 8 || exit
while true; do
    "$PY" -B src/control22.py "$@" && break
    sleep 60
done
