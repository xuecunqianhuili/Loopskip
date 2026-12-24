#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
source src/twin_env.sh
: "${R13_GPU:?}" "${R13_VK:?}" "${CUDA_VISIBLE_DEVICES:?}"
exec 9>"$OUT/tmp/gpu$R13_GPU.lock"
flock -n 9 || exit 1
for cell in "$@"; do
 celltask=${cell%:*}
 cond=${cell#*:}
 log=$OUT/logs/twin_probe-$celltask-$cond-$(date +%s)
 python - <<'PY'
import os,resources
d=resources.gpus()[int(os.environ['R13_GPU'])]
print(d,flush=True)
assert d['uuid']==os.environ['CUDA_VISIBLE_DEVICES'] and d['free_MiB']>10240 and not d['protected']
PY
 echo "$log"
 nvidia-smi --id="$R13_GPU" --query-gpu=timestamp,index,memory.free,utilization.gpu --format=csv,noheader,nounits >"$log.csv"
 timeout 480 python -u src/twin_initial.py "$celltask" "$cond" >"$log.log" 2>&1 &
 child=$!
 trap 'kill -TERM "$child" 2>/dev/null || true' EXIT
 while kill -0 "$child" 2>/dev/null; do
   nvidia-smi --id="$R13_GPU" --query-gpu=timestamp,index,memory.free,utilization.gpu --format=csv,noheader,nounits >>"$log.csv"
   if (( $(tail -1 "$log.csv" | cut -d, -f3) < 2048 )); then echo "VRAM pressure"; exit 1; fi
   sleep 1
 done
 wait "$child" || { tail -40 "$log.log"; exit 1; }
 trap - EXIT
 tail -8 "$log.log"
done
