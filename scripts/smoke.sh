#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
output=${1:-outputs/quick}
device=${DEVICE:-cpu}
python scripts/prepare_robomimic.py
python -m loopskip.train "device=$device" model.width=32 model.heads=4 model.horizon=6 \
    train.batch_size=8 train.workers=0 train.steps=4 train.valid_batches=2 "output=$output/elastic"
checkpoint="$output/elastic/latest.pt"
python -m loopskip.stage2 "device=$device" "checkpoint=$checkpoint" "output=$output/router" \
    workers=0 batch_size=16 max_batches=4 target_depth=12 epochs=2
common=(--device "$device" --checkpoint "$checkpoint" --router "$output/router/joint.pt")
python -m loopskip.eval.parallel_rollout "${common[@]}" --tasks lift square --modes 0 6 router oracle \
    --steps 2 --limit 8 --execute 4 --episodes 1 --output "$output/roll"
python -m loopskip.eval.latency_profiler "${common[@]}" --warmup 1 --runs 4 --steps 2 --output "$output/ms.jsonl"
python -m loopskip.utils.report "$output/roll" --latency "$output/ms.jsonl"
python -m loopskip.utils.vis_depth_trace "$output/roll"
