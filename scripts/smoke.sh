#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
OUT="${1:-outputs/smoke}"
"$PYTHON" scripts/make_smoke_data.py --output "$OUT"
"$PYTHON" -m loopskip.train --config "$OUT/stage1.yaml"
for SPLIT in train val; do
  "$PYTHON" -m loopskip.eval.oracle_labeller --checkpoint "$OUT/elastic/latest.pt" --split "$SPLIT" --output "$OUT/oracle_$SPLIT" --device cpu --batch-size 16
done
"$PYTHON" -m loopskip.train_router --config "$OUT/stage2.yaml"
"$PYTHON" -m loopskip.eval.latency_profiler --checkpoint "$OUT/elastic/latest.pt" --router "$OUT/router/best.pt" --output "$OUT/latency_cpu.json" --device cpu --warmup 2 --iterations 5 --observations 2

