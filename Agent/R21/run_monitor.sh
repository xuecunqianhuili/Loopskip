#!/bin/bash
set -Eeuo pipefail
cd /home/jmguo/code/LooSkip/Agent/R21
source ./env.sh
exec 7>run/monitor.lock
flock -n 7
while [[ ! -e DONE ]]; do
   "$EASY" src/wait21.py 1200 || break
   [[ -f DONE ]] && break
   if grep -q '"stage": "INTERRUPTED"' STATUS.json; then exit 1; fi
   sleep 5
done
