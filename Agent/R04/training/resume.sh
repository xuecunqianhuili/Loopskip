#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
exec 9>"$here/.train.lock"
flock -n 9 || { echo 'Another R04 training supervisor holds the lock.' >&2; exit 73; }
: "${CUDA_VISIBLE_DEVICES:?Pass a list of preflight-approved physical GPU UUIDs}"
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
world=${#devices[@]}
[[ "$world" = 8 || "$world" = 4 ]] || { echo "Need 8 or 4 approved UUIDs" >&2; exit 2; }
for d in "${devices[@]}"; do
    [[ "$d" =~ ^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$ ]] || exit 2
done
[[ $(printf '%s\n' "${devices[@]}" | sort -u | wc -l) = "$world" ]] || exit 2
export PATH="/home/jmguo/miniconda3/envs/loopskip/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH="$here/trainwork"
export WAM_TEACHER_GRAPH=1 WAM_COMPACT_KV=1 WAM_PREFETCH=1
unset WAM_EAGER WAM_NO_COMPILE
exec > >(tee -a "$here/train.log") 2>&1
echo "$(date -u -Iseconds) R04 Stage 1 resume, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
trap 'rc=$?; echo "$rc" > "$here/train.exit"; exit "$rc"' EXIT
cd "$here/trainwork"
CUDA_VISIBLE_DEVICES='' python ../audit.py --prepare "$world"
if [[ ! -s ../checkpoints/final.pt ]]; then
    python -u -m torch.distributed.run --standalone --nproc_per_node="$world" -m loopskip.wam.train --config "../stage1_${world}.yaml" --resume
fi
CUDA_VISIBLE_DEVICES='' python ../audit.py --finish
