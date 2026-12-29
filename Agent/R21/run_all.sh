#!/bin/bash
set -Eeuo pipefail
umask 077
source ./env.sh
exec 9>run/supervisor.lock
flock -n 9
exec nice -n 8 "$EASY" -u src/control21.py
