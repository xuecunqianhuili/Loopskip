#!/bin/bash
set -eu
umask 077
cd /home/jmguo/code/LooSkip/Agent/R21C
source env.sh
exec 9>run/control.lock
flock -n 9
while [[ ! -f DONE ]]; do
 "$EASY" -u src/controlc.py && exit 0
 sleep 15
done
