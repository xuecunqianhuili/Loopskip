#!/usr/bin/env bash
# Run after 01 (or observation-only preparation), using the training or LIBERO environment as appropriate.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage="${1:?Expected configure, train, route, paired, core or full}"
h="${2:?Expected 8 or 32}"
case "$h" in
  8) prefix=h8_e8_ ;;
  32) prefix= ;;
  *) echo "Expected horizon 8 or 32" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
root=results/libero
logs=$root/training_logs
oracle=$root/oracle_and_router_fit
train_cfg="$logs/${prefix}stage1_wam_skip.yaml"
router_cfg="$oracle/${prefix}stage2_wam_router.yaml"
train_dir="outputs/wam_libero/${prefix}stage1_skip7"
router_dir="outputs/wam_libero/${prefix}stage2_routers"
mkdir -p "$logs" "$oracle" "$root/env_and_hardware"
case "$stage" in
  configure)
    python - "$h" "$train_cfg" "$router_cfg" "$train_dir" "$router_dir" <<'PY'
import os, sys, yaml
from pathlib import Path
h, training, routing, train_dir, router_dir = sys.argv[1:]
h = int(h)
execute = 8 if h == 8 else 10
for target, changes in [
    (training, dict(output=train_dir, end_prefix=execute, checkpoint_above=120 if h == 8 else 90,
                    checkpoint_every=250, microbatch=int(os.getenv("MICROBATCH", "32")))),
    (routing, dict(output=router_dir, checkpoint=f"{train_dir}/final.pt", exec_prefix=execute)),
]:
    base = "stage1_wam_skip" if target == training else "stage2_wam_router"
    cfg = yaml.safe_load(Path(f"configs/wam_libero/{base}.yaml").read_text())
    cfg.update(changes, action_horizon=h)
    if os.getenv("OBS_ONLY", "0") == "1":
        cfg.update(first_frame_only=True, latents="data/prepared/libero/observations")
    path = Path(target)
    if path.exists() and yaml.safe_load(path.read_text()) != cfg:
        raise SystemExit(f"Existing experiment configuration differs in {path}")
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
    ;;
  train)
    args=()
    if [[ -f "$train_dir/latest.pt" ]]; then args+=(--resume); fi
    if [[ ! -f "$train_dir/final.pt" ]]; then
      chosen=$(python scripts/wam_libero/training_gpus.py)
      export CUDA_VISIBLE_DEVICES="$chosen" TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}"
      torchrun --standalone --nproc_per_node="${GPUS:-4}" -m loopskip.wam.train --config "$train_cfg" "${args[@]}"
    fi
    test -s "$train_dir/final.pt"
    cp "$train_dir/metrics.jsonl" "$logs/${prefix}stage1_skip7_metrics.jsonl"
    ;;
  route)
    export CUDA_VISIBLE_DEVICES="${ROUTER_GPU:-0}"
    python -m loopskip.wam.stage2 --config "$router_cfg" --operation both --family all --pending
    for family in joint state skip loop; do
      if [[ ! -s "$oracle/${prefix}${family}_train.jsonl" ]]; then
        cp "$router_dir/${family}_train.jsonl" "$oracle/${prefix}${family}_train.jsonl"
      fi
    done
    cp "$router_dir/labels_manifest.json" "$oracle/${prefix}labels_manifest.json"
    ;;
  paired)
    source scripts/wam_libero/harness_env.sh
    if [[ "$h" == 32 && "${RUN_QUICK:-1}" == 1 ]]; then
      TIER=quick bash scripts/wam_libero/04_eval_all_libero.sh
    fi
    source scripts/wam_libero/eval_plan.sh
    wam_plan_start
    common=(--checkpoint "$train_dir/final.pt" --dataset-stats data/prepared/libero/dataset_stats.json
      --text-cache data/prepared/libero/text --gpus "${EVAL_GPUS:-0,1,2,3}" --trials 50 --seed 42)
    evaluate() {
      local group="$1" name="${prefix}$2"
      shift 2
      wam_plan_add "${common[@]}" --tag "$name" --out "$root/$group/$name" "$@"
    }
    joint=(--mode router --router "$router_dir/joint.pt" --video-mode auto)
    evaluate dynamic_routing joint2d_dual_balanced_n2 "${joint[@]}" --steps 2 --epsilon 0.08 0.16
    if [[ -z "$wam_plan" ]]; then python -m loopskip.wam.collect_results "$root"; fi
    evaluate static_gears static_g6_n2 --mode 6 --steps 2 --video-mode full30
    evaluate static_gears static_g1_n2 --mode 1 --steps 2 --video-mode full30
    evaluate dynamic_routing joint2d_dual_fast_n2 "${joint[@]}" --steps 2 --epsilon 0.14 0.28
    wam_plan_finish
    python -m loopskip.wam.collect_results "$root"
    ;;
  core|full)
    [[ "$h" == 32 ]] || { echo 'Use paired for 8/8' >&2; exit 2; }
    if [[ "$stage" == full && -s outputs/wam_runs/full_eval_env.sh ]]; then
      source outputs/wam_runs/full_eval_env.sh
    fi
    TIER="$stage" bash scripts/wam_libero/04_eval_all_libero.sh
    ;;
  *) exit 2 ;;
esac
