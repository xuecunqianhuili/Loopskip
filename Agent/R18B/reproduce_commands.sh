#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/jmguo/code/LooSkip/Agent/R18B
if [[ $# == 0 ]]; then exec /bin/bash ./launch.sh; fi
[[ $# == 1 && "$1" == --verify ]] || exit 64
test -s DONE
test -f libero_config/config.yaml
for d in tmp cache mpl numba etc cuda; do test -d "runtime/$d"; done
exec 9<run/coordinator.lock
flock --shared 9
sha256sum -c --status DONE
source ./env.sh
export CUDA_VISIBLE_DEVICES=""
"$EASY" -B src/audit18.py --verify
"$EASY" -B src/freeze18.py --verify
"$EASY" -B src/restart18.py --verify
"$EASY" -B src/stats18.py --history --readonly
"$EASY" -B src/audit_waves18.py --readonly
"$EASY" -B src/stats18.py --readonly
"$EASY" -B src/verify_stats18.py --readonly
"$EASY" -B src/latency18.py --verify
"$EASY" -B src/cost18.py --verify
"$EASY" -B src/report18.py --verify
"$EASY" -B src/finalize18.py --verify
