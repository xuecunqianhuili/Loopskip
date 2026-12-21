#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

# Run on an EXCLUSIVE idle RTX 3090 (default GPU 7) for clean Batch=1 wall-clock latency measurements
export CUDA_VISIBLE_DEVICES="${PROFILE_GPU:-7}"
check_idle_3090() {
  local gpu_name other_pids
  gpu_name=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name --format=csv,noheader)
  if [[ "$gpu_name" != "NVIDIA GeForce RTX 3090" ]]; then
    echo "Expected an exclusive RTX 3090, found $gpu_name. No official timing file written." >&2
    return 1
  fi
  other_pids=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
  if [[ -n "$other_pids" ]]; then echo "GPU is in use" >&2; return 1; fi
}
check_idle_3090

CKPT="${CKPT:-outputs/wam_libero/stage1_skip7/final.pt}"
ROUTER_DIR="${ROUTER_DIR:-outputs/wam_libero/stage2_routers}"
STATS="${STATS:-data/prepared/libero/dataset_stats.json}"
TEXT_CACHE="${TEXT_CACHE:-data/prepared/libero/text}"
VAE="${VAE:-checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth}"
WAN="${WAN:-checkpoints/Wan2.1-T2V-1.3B}"
OUT="results/libero/latency_3090/latency_breakdown.jsonl"

mkdir -p results/libero/latency_3090 results/libero/env_and_hardware
partial=$(mktemp "$OUT.XXXXXX.tmp")
trap 'rm -f "$partial"' EXIT

COMMON=(--checkpoint "$CKPT" --dataset-stats "$STATS" --vae "$VAE" --wan "$WAN" --text-cache "$TEXT_CACHE" --backend compile --warmup 20 --runs 100 --output "$partial")

# 1. Static Gears 0..6 (both full30 and fast12 video prefill for gears 0..3)
for G in 0 1 2 3 4 5 6; do
  python -m loopskip.wam.latency_profiler "${COMMON[@]}" --modes "$G" --steps 2 5 10 --video-mode full30 --tag "static_g${G}_n2"
done
for G in 0 1 2 3; do
  python -m loopskip.wam.latency_profiler "${COMMON[@]}" --modes "$G" --steps 2 --video-mode fast12 --tag "static_g${G}_fast12_n2"
done

# 2. Dual-Expert 2D Error-Predicting Router across thresholds
for SCALE in "0.04 0.08 tight" "0.08 0.16 balanced" "0.14 0.28 fast" "0.22 0.40 ultrafast"; do
  read -r E0 E1 LABEL <<< "$SCALE"
  python -m loopskip.wam.latency_profiler "${COMMON[@]}" --router "$ROUTER_DIR/joint.pt" \
    --modes router --steps 2 5 10 --video-mode auto --epsilon "$E0" "$E1" --tag "joint2d_dual_${LABEL}_n2"
done

# 3. Action-only 2D Router (frozen 30L video) & 1D / Skip / Loop families
python -m loopskip.wam.latency_profiler "${COMMON[@]}" --router "$ROUTER_DIR/joint.pt" \
  --modes router --steps 2 --video-mode full30 --epsilon 0.08 0.16 --tag "ablation_action_only_full30_n2"

for FAM in state skip loop; do
  python -m loopskip.wam.latency_profiler "${COMMON[@]}" --router "$ROUTER_DIR/${FAM}.pt" \
    --modes router --steps 2 --video-mode full30 --epsilon 0.08 0.16 --tag "${FAM}_full30_n2"
done

check_idle_3090
python - "$partial" <<'PY'
import json, sys, subprocess
from pathlib import Path
from loopskip.wam.experiment_audit import required_timings, valid_timing
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
if len(rows) != 41 or {r["tag"] for r in rows} != required_timings() or not all(
    valid_timing(r) and r["tag"].endswith(f'_n{r["steps"]}') for r in rows
):
    raise SystemExit("Unexpected 3090 tags, hardware, batch or horizon")
Path("results/libero/env_and_hardware/profile_host_manifest.json").write_text(json.dumps(
    dict(gpu=rows[0]["gpu_name"], torch=rows[0]["torch_version"], batch_size=1,
         git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()), indent=2))
PY
mv "$partial" "$OUT"
python -m loopskip.wam.collect_results results/libero
echo "Latency profiling complete -> $OUT and results/libero/paired_stats_and_plots/master_table.csv"
