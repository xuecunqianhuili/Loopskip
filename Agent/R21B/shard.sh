#!/usr/bin/env bash
set -euo pipefail
cd /home/jmguo/code/LooSkip/Agent/R21B
umask 077
source env.sh
exec 9>run/shard.lock
flock -n 9
exec nice -n 7 "$EASY" -u src/parallelb.py
