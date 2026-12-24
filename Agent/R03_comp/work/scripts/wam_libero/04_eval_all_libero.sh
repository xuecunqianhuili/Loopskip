#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

# quick = 4 smaller runs, core = 6 complete + 4 focused runs, full = 24 complete runs.
export TIER="${TIER:-core}"
case "$TIER" in quick|core|full) ;; *) echo "Unknown TIER=$TIER" >&2; exit 2;; esac

source scripts/wam_libero/harness_env.sh
python -c 'from loopskip.data.libero_datamodule import benchmark_module; benchmark_module()'
export LIBERO_CONFIG_PATH="$PWD/outputs/libero_config"

GPUS="${EVAL_GPUS:-0,1,2,3,4,5}"
CKPT="${CKPT:-outputs/wam_libero/stage1_skip7/final.pt}"
ROUTER_DIR="${ROUTER_DIR:-outputs/wam_libero/stage2_routers}"
STATS="${STATS:-data/prepared/libero/dataset_stats.json}"
TEXT_CACHE="${TEXT_CACHE:-data/prepared/libero/text}"
VAE="${VAE:-checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth}"
WAN="${WAN:-checkpoints/Wan2.1-T2V-1.3B}"

mkdir -p results/libero/env_and_hardware
CUDA_VISIBLE_DEVICES="$GPUS" python -c '
import json, os, platform, subprocess, sys, torch
from importlib.metadata import version
info = {
    "evaluation_framework": "vla-evaluation-harness",
    "harness_root": os.environ["WAM_HARNESS_ROOT"],
    "tier": os.environ.get("TIER", "core"),
    "git_commit": subprocess.getoutput("git rev-parse HEAD"),
    "gpu_ids": os.environ.get("EVAL_GPUS", "0,1,2,3,4,5"),
    "robosuite": version("robosuite"),
    "mujoco": version("mujoco"),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpus": [],
}
# A missing device must not block validation of already completed task files.
# Each new worker still initializes its own assigned GPU before taking a task.
try:
    info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
except (RuntimeError, torch.cuda.DeferredCudaCallError) as exc:
    info["gpu_query_error"] = str(exc)
    print("Evaluation GPU inventory failed:", exc, file=sys.stderr)
with open("results/libero/env_and_hardware/eval_host_manifest.json", "w") as f:
    json.dump(info, f, indent=2)
'

if [[ ${MANIFEST_ONLY:-0} == 1 ]]; then exit 0; fi
source scripts/wam_libero/eval_plan.sh
wam_plan_start
BASE_ARGS=(--dataset-stats "$STATS" --vae "$VAE" --wan "$WAN" --text-cache "$TEXT_CACHE" --gpus "$GPUS")

if [[ "$TIER" == "quick" ]]; then
  echo "=== [TIER=quick] Spatial + Long sanity checks ==="
  Q_ARGS=("${BASE_ARGS[@]}" --suites "libero_spatial,libero_10" --trials "${TRIALS:-20}")
  for G in 1 3 6; do
    wam_plan_add --checkpoint "$CKPT" "${Q_ARGS[@]}" \
      --mode "$G" --steps 2 --video-mode full30 --tag "quick_static_g${G}_n2" \
      --out "results/libero/static_gears/quick_static_g${G}_n2"
  done
  wam_plan_add --checkpoint "$CKPT" --router "$ROUTER_DIR/joint.pt" "${Q_ARGS[@]}" \
    --mode router --steps 2 --video-mode auto --epsilon 0.08 0.16 --videos 1 \
    --tag "quick_joint2d_dual_balanced_n2" \
    --out "results/libero/dynamic_routing/quick_joint2d_dual_balanced_n2"
  wam_plan_finish
  python -m loopskip.wam.collect_results results/libero
  exit 0
fi

TRIALS="${TRIALS:-50}"
FULL_ARGS=("${BASE_ARGS[@]}" --trials "$TRIALS")
SUB_ARGS=("${BASE_ARGS[@]}" --suites "libero_spatial,libero_10" --trials "$TRIALS")

echo "=== [1/4] Official Pretrained Baselines (4 suites x 50 trials) ==="
if [[ ${SKIP_OFFICIAL:-0} == 0 ]]; then
  test -s checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt
  KA_LIST=(1 4)
  [[ "$TIER" == "full" ]] && KA_LIST=(1 2 4)
  for KA in "${KA_LIST[@]}"; do
    wam_plan_add --official \
      --text-cache "$TEXT_CACHE" \
      --checkpoint checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt --action-loops "$KA" --steps 2 \
      --gpus "$GPUS" --trials "$TRIALS" --out "results/libero/baselines/loopedwam_e_ka${KA}_n2"
  done
fi
if [[ "$TIER" == "full" && ${SKIP_OFFICIAL:-0} == 0 ]]; then
  test -s checkpoints/LoopedWAM/libero/LoopedWAM/policy.pt
  wam_plan_add --official \
    --text-cache "$TEXT_CACHE" \
    --checkpoint checkpoints/LoopedWAM/libero/LoopedWAM/policy.pt --steps 10 \
    --gpus "$GPUS" --trials "$TRIALS" --out results/libero/baselines/teacher_loopedwam_n10
fi

if [[ ${OFFICIAL_ONLY:-0} == 1 ]]; then
  wam_plan_finish
  python -m loopskip.wam.collect_results results/libero
  exit 0
fi
echo "=== [2/4] Unified LoopedWAM-Skip Static Gears ==="
# In core tier: evaluate Gear-1 (6L fast) and Gear-6 (30L slow ceiling) across all 4 suites; full tier runs all 0..6
GEAR_LIST=(1 6)
[[ "$TIER" == "full" ]] && GEAR_LIST=(0 1 2 3 4 5 6)
for G in "${GEAR_LIST[@]}"; do
  wam_plan_add --checkpoint "$CKPT" "${FULL_ARGS[@]}" \
    --mode "$G" --steps 2 --video-mode full30 --tag "static_g${G}_n2" \
    --out "results/libero/static_gears/static_g${G}_n2"
done

echo "=== [3/4] Main Table Autonomous 2D LoopSkip (4 suites x 50 trials) ==="
SWEEP_LIST=("0.08 0.16 balanced" "0.14 0.28 fast")
[[ "$TIER" == "full" ]] && SWEEP_LIST=("0.04 0.08 tight" "0.08 0.16 balanced" "0.14 0.28 fast" "0.22 0.40 ultrafast")
for SCALE in "${SWEEP_LIST[@]}"; do
  read -r E0 E1 LABEL <<< "$SCALE"
  wam_plan_add --checkpoint "$CKPT" --router "$ROUTER_DIR/joint.pt" "${FULL_ARGS[@]}" \
    --mode router --steps 2 --video-mode auto --epsilon "$E0" "$E1" --videos 1 \
    --tag "joint2d_dual_${LABEL}_n2" \
    --out "results/libero/dynamic_routing/joint2d_dual_${LABEL}_n2"
done

if [[ "$TIER" == "full" ]]; then
  for N in 5 10; do
    wam_plan_add --checkpoint "$CKPT" --router "$ROUTER_DIR/joint.pt" "${FULL_ARGS[@]}" \
      --mode router --steps "$N" --video-mode auto --epsilon 0.08 0.16 \
      --tag "joint2d_dual_balanced_n${N}" \
      --out "results/libero/dynamic_routing/joint2d_dual_balanced_n${N}"
  done
fi

echo "=== [4/4] Focused Ablations (Spatial + Long subset in core tier; all 4 suites in full tier) ==="
AB_ARGS=("${SUB_ARGS[@]}")
[[ "$TIER" == "full" ]] && AB_ARGS=("${FULL_ARGS[@]}")

for FAM in state skip loop; do
  wam_plan_add --checkpoint "$CKPT" --router "$ROUTER_DIR/${FAM}.pt" "${AB_ARGS[@]}" \
    --mode router --steps 2 --video-mode full30 --epsilon 0.08 0.16 \
    --tag "${FAM}_full30_n2" \
    --out "results/libero/dynamic_routing/${FAM}_full30_n2"
done

wam_plan_add --checkpoint "$CKPT" --router "$ROUTER_DIR/joint.pt" "${AB_ARGS[@]}" \
  --mode router --steps 2 --video-mode full30 --epsilon 0.08 0.16 \
  --tag "ablation_action_only_full30_n2" \
  --out "results/libero/ablations/ablation_action_only_full30_n2"

if [[ "$TIER" == "full" ]]; then
  wam_plan_add --checkpoint "$CKPT" "${AB_ARGS[@]}" \
    --mode oracle --steps 2 --video-mode full30 --epsilon 0.08 0.16 \
    --tag "oracle_n2" --out "results/libero/dynamic_routing/oracle_n2"
  wam_plan_add --checkpoint "$CKPT" --router "$ROUTER_DIR/joint.pt" "${AB_ARGS[@]}" \
    --mode router --steps 2 --video-mode auto --decision-mode classify \
    --tag "ablation_discrete_ce_router_n2" \
    --out "results/libero/ablations/ablation_discrete_ce_router_n2"
  wam_plan_add --checkpoint "$CKPT" --router "$ROUTER_DIR/joint.pt" "${AB_ARGS[@]}" \
    --mode router --steps 2 --video-mode auto --epsilon 0.08 0.16 --rolling-noise \
    --tag "ablation_rolling_noise_n2" \
    --out "results/libero/ablations/ablation_rolling_noise_n2"
fi

wam_plan_finish
python -m loopskip.wam.collect_results results/libero
