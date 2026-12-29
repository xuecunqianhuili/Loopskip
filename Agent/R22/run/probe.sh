#!/bin/bash
set -eu
source /home/jmguo/code/LooSkip/Agent/R22/env.sh
for i in "$@"; do
    CUDA_VISIBLE_DEVICES=$("$PY" -c 'import common22 as c,sys;print(c.DEV[int(sys.argv[1])]["uuid"])' "$i")
    export CUDA_VISIBLE_DEVICES
    nice -n 18 "$PY" -B src/render22.py "$i" >>"logs/render-$i.log" 2>&1 || true
done
