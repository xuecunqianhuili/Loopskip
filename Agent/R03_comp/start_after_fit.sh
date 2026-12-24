#!/bin/bash
set -e
cd "$(dirname "$0")"
python - <<'PY'
import os,ctypes
from pathlib import Path
lib=ctypes.CDLL(None)
fd=lib.inotify_init1(0)
assert lib.inotify_add_watch(fd,b'logs',8)>0
p=Path('logs/fit_check.rc')
while not p.is_file() or not p.stat().st_size:
    os.read(fd,65536)
for step in ['extract','train','precheck','fit_check']:
    assert (Path('logs')/(step+'.rc')).read_text().strip()=='0',step
PY
bash resume.sh
sleep 3
tmux has-session -t '=LooSkip_R03_comp'
cat raw/current.json
ps -p "$(python -c "import json;print(json.load(open('raw/current.json'))['controller'])")" -o pid,ppid,etime,args
date -u
