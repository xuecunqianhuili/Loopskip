#!/bin/bash
set -eu
cd /home/jmguo/code/LooSkip/Agent/R24
source env.sh
export CUDA_VISIBLE_DEVICES=''
exec 8>state/finalize.lock
flock -n 8 || exit 0
while ! test -f checks/dispatch_closed.json; do sleep 10; done
date -Ins
./verify.sh publish
date -Ins
