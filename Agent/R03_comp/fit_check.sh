#!/bin/bash
set -e
cd "$(dirname "$0")"
exec 9>training/fit.lock
flock -n 9
if [[ ! -f logs/extract.rc ]]; then
    python - <<'PY'
import os,ctypes
from pathlib import Path
lib=ctypes.CDLL(None)
fd=lib.inotify_init1(0)
assert lib.inotify_add_watch(fd,b'logs',8)>0
while not Path('logs/extract.rc').exists():
    os.read(fd,65536)
PY
fi
[[ "$(cat logs/extract.rc)" == 0 ]]
if [[ ! -f training/adapter.pt ]];then
    rc=0
    (source env.sh 3; python "$R/fit.py") >>logs/train.log 2>&1 || rc=$?
    echo "$rc" >logs/train.rc
    [[ "$rc" == 0 ]]
fi
if [[ ! -f raw/pre32.json ]]; then
    rc=0
    (source env.sh 3; python "$R/precheck.py" --student 32 --out "$R/raw/pre32.json") >>logs/precheck.log 2>&1 || rc=$?
    echo "$rc" >logs/precheck.rc
    [[ "$rc" == 0 ]]
fi
