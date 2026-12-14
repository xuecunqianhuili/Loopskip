#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="${1:-configs/wam_libero/stage1_wam_skip.yaml}"
shift || true

torchrun --standalone --nproc_per_node="${GPUS:-4}" -m loopskip.wam.train --config "$CONFIG" "$@"

mkdir -p results/libero/training_logs
cp -f outputs/wam_libero/stage1_skip7/metrics.jsonl results/libero/training_logs/stage1_skip7_metrics.jsonl
cp -f "$CONFIG" results/libero/training_logs/stage1_wam_skip.yaml
echo "Saved Stage-1 training logs to results/libero/training_logs/"
