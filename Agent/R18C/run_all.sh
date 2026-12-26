#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd /home/jmguo/code/LooSkip/Agent/R18C
source ./env.sh
exec 9>run/coordinator.lock
flock -n 9 || exit 73
echo "$(date -Is) R18C start pid=$$"
exec 7</dev/tty
exec "$EASY" -u src/supervisor18.py </dev/null
