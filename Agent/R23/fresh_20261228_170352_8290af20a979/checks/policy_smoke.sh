set -eu
source "$1/bin/active"
cd "$WORK"
test "$2" = "$RUN_ID"
while ! test -s plans/policy.sha256; do sleep 2; done
sha256sum -c plans/policy.sha256
date -Is
nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv
gpu=GPU-07690882-4a11-05d3-1d37-985ed2ea27a8
if [ "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 10240 ]; then
  gpu=$(nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits | awk -F', ' '$1!=2 && $1!=6 && $3>10240 {print $3,$2}' | sort -rn | head -1 | cut -d' ' -f2)
fi
test -n "$gpu"
export CUDA_VISIBLE_DEVICES="$gpu"
python -u checks/policy_smoke.py
date -Is
