#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

export CUDA_VISIBLE_DEVICES="${ROUTER_GPU:-0}"
CONFIG="${1:-configs/wam_libero/stage2_wam_router.yaml}"

python -m loopskip.wam.stage2 --config "$CONFIG" --operation both --family all

mkdir -p results/libero/oracle_and_router_fit
cp -f outputs/wam_libero/stage2_routers/*_train.jsonl results/libero/oracle_and_router_fit/
cp -f outputs/wam_libero/stage2_routers/labels_manifest.json results/libero/oracle_and_router_fit/
cp -f "$CONFIG" results/libero/oracle_and_router_fit/stage2_wam_router.yaml
echo "Saved Stage-2 router training curves and manifest to results/libero/oracle_and_router_fit/"
