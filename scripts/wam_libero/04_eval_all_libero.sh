#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

GPUS="${EVAL_GPUS:-0,1,2,3,4,5}"
CKPT="${CKPT:-outputs/wam_libero/stage1_skip7/final.pt}"
ROUTER_DIR="${ROUTER_DIR:-outputs/wam_libero/stage2_routers}"
STATS="${STATS:-data/prepared/libero/dataset_stats.json}"
TEXT_CACHE="${TEXT_CACHE:-data/prepared/libero/text}"
VAE="${VAE:-checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth}"
WAN="${WAN:-checkpoints/Wan2.1-T2V-1.3B}"
TRIALS="${TRIALS:-50}"

mkdir -p results/libero/env_and_hardware
python -c '
import json, platform, subprocess, torch
info = {
    "git_commit": subprocess.getoutput("git rev-parse HEAD"),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
}
with open("results/libero/env_and_hardware/eval_host_manifest.json", "w") as f:
    json.dump(info, f, indent=2)
'

COMMON=(--dataset-stats "$STATS" --vae "$VAE" --wan "$WAN" --text-cache "$TEXT_CACHE" --trials "$TRIALS" --gpus "$GPUS")

echo "=== [1/4] Official Pretrained Baselines (LoopedWAM & LoopedWAM-E) ==="
if [[ -f checkpoints/LoopedWAM/libero/LoopedWAM/policy.pt ]]; then
  PYTHONPATH=third_git/LoopedWAM/src python third_git/LoopedWAM/experiments/libero/eval_libero.py \
    --checkpoint checkpoints/LoopedWAM/libero/LoopedWAM/policy.pt --steps 10 \
    --gpus "$GPUS" --trials "$TRIALS" --out results/libero/baselines/teacher_loopedwam_n10
fi
if [[ -f checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt ]]; then
  for KA in 1 2 4; do
    PYTHONPATH=third_git/LoopedWAM/src python third_git/LoopedWAM/experiments/libero/eval_libero.py \
      --checkpoint checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt --action-loops "$KA" --steps 2 \
      --gpus "$GPUS" --trials "$TRIALS" --out "results/libero/baselines/loopedwam_e_ka${KA}_n2"
  done
fi

echo "=== [2/4] Unified LoopedWAM-Skip Static Gears 0..6 (4L..30L, N=2) ==="
for G in 0 1 2 3 4 5 6; do
  python -m loopskip.wam.eval_libero --checkpoint "$CKPT" "${COMMON[@]}" \
    --mode "$G" --steps 2 --video-mode full30 --tag "static_g${G}_n2" \
    --out "results/libero/static_gears/static_g${G}_n2"
done

echo "=== [3/4] Autonomous Routing Families & Zero-Retrain Pareto Threshold Sweep ==="
# Zero-retrain continuous threshold sweep on the SINGLE Error-Predicting 2D Router (Dual Fast/Slow Video + Action)
for SCALE in "0.04 0.08 tight" "0.08 0.16 balanced" "0.14 0.28 fast" "0.22 0.40 ultrafast"; do
  read -r E0 E1 LABEL <<< "$SCALE"
  python -m loopskip.wam.eval_libero --checkpoint "$CKPT" --router "$ROUTER_DIR/joint.pt" "${COMMON[@]}" \
    --mode router --steps 2 --video-mode auto --epsilon "$E0" "$E1" --videos 1 \
    --tag "joint2d_dual_${LABEL}_n2" \
    --out "results/libero/dynamic_routing/joint2d_dual_${LABEL}_n2"
done

# Step count sweep N=5 and N=10 at balanced threshold
for N in 5 10; do
  python -m loopskip.wam.eval_libero --checkpoint "$CKPT" --router "$ROUTER_DIR/joint.pt" "${COMMON[@]}" \
    --mode router --steps "$N" --video-mode auto --epsilon 0.08 0.16 \
    --tag "joint2d_dual_balanced_n${N}" \
    --out "results/libero/dynamic_routing/joint2d_dual_balanced_n${N}"
done

# Restricted & 1D Router Family Baselines (state 1D, skip-only 0..3, loop-only 3..6, online Oracle)
for FAM in state skip loop; do
  python -m loopskip.wam.eval_libero --checkpoint "$CKPT" --router "$ROUTER_DIR/${FAM}.pt" "${COMMON[@]}" \
    --mode router --steps 2 --video-mode full30 --epsilon 0.08 0.16 \
    --tag "${FAM}_full30_n2" \
    --out "results/libero/dynamic_routing/${FAM}_full30_n2"
done

python -m loopskip.wam.eval_libero --checkpoint "$CKPT" "${COMMON[@]}" \
  --mode oracle --steps 2 --video-mode full30 --epsilon 0.08 0.16 \
  --tag "oracle_n2" --out "results/libero/dynamic_routing/oracle_n2"

echo "=== [4/4] Key Ablations (Action-Only Frozen30 Video vs Dual Video+Action; Discrete CE vs Error-Pred; Rolling Noise) ==="
python -m loopskip.wam.eval_libero --checkpoint "$CKPT" --router "$ROUTER_DIR/joint.pt" "${COMMON[@]}" \
  --mode router --steps 2 --video-mode full30 --epsilon 0.08 0.16 \
  --tag "ablation_action_only_full30_n2" \
  --out "results/libero/ablations/ablation_action_only_full30_n2"

python -m loopskip.wam.eval_libero --checkpoint "$CKPT" --router "$ROUTER_DIR/joint.pt" "${COMMON[@]}" \
  --mode router --steps 2 --video-mode auto --decision-mode classify \
  --tag "ablation_discrete_ce_router_n2" \
  --out "results/libero/ablations/ablation_discrete_ce_router_n2"

python -m loopskip.wam.eval_libero --checkpoint "$CKPT" --router "$ROUTER_DIR/joint.pt" "${COMMON[@]}" \
  --mode router --steps 2 --video-mode auto --epsilon 0.08 0.16 --rolling-noise \
  --tag "ablation_rolling_noise_n2" \
  --out "results/libero/ablations/ablation_rolling_noise_n2"

python -m loopskip.wam.collect_results results/libero
