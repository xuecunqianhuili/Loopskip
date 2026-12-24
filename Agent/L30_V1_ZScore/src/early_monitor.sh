#!/usr/bin/env bash
# Independent observation of the M1 startup. No CUDA contexts or optimizer updates.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
while [[ ! -f training/M1/latest.pt ]]; do
    if [[ -f checks/stage.json ]] && grep -q '"label": "STOPPED"' checks/stage.json; then exit 1; fi
    sleep 5
done
nice -n 15 "$TRAIN" src/inspect_run.py snapshot
while ! "$TRAIN" - <<'PY'
from common import OUT,read
import time
p=read(OUT/"training/M1/progress.json")
stage=read(OUT/"checks/watch_last.json")
raise SystemExit(int(not (time.time()-p["unix"]+p["wall_s"]>=1810 and stage['reason']=='1800 seconds')))
PY
do
    if grep -q '"label": "STOPPED"' checks/stage.json; then exit 1; fi
    sleep 5
done
nice -n 15 "$TRAIN" src/inspect_run.py 30min
"$TRAIN" src/report30.py
