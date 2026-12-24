#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$1
[[ "$id" =~ ^[0-5]$ && ! -f "raw/smoke_$id.json" && -s "logs/smoke$id.rc" ]]
exec 9>"raw/probe_$id.lock"
flock -n 9
log="$PWD/logs/smoke${id}_retry_$(date +%s)"
source env.sh "$id" "$id"
rc=0
timeout -k 30 1200 python -u "$R/smoke.py" >"$log.log" 2>&1 || rc=$?
echo "$rc" >"$log.rc"
exit "$rc"
