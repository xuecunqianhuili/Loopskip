#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PYTHON="${PYTHON:-python}"
CHECKPOINT="${1:?checkpoint required}"
ROUTER_CONFIG="${2:-configs/stage2_router_robomimic.yaml}"
OUT="${OUTPUT_ROOT:-outputs/oracle}"
DEVICE="${DEVICE:-cuda}"
for SPLIT in train val; do
  "$PYTHON" -m loopskip.eval.oracle_labeller --checkpoint "$CHECKPOINT" --output "$OUT/$SPLIT" --split "$SPLIT" --device "$DEVICE"
done
# Infer dimensions from the backbone rather than guessing the state padding.
read -r HIDDEN PROPRIO < <("$PYTHON" -c 'import sys,torch; c=torch.load(sys.argv[1],map_location="cpu",weights_only=False)["config"]["model"]; print(c["hidden_dim"],c["proprio_dim"])' "$CHECKPOINT")
for MODE in 1d 2d; do
  for EPSILON in ${EPSILONS:-0.001 0.01 0.1}; do
    "$PYTHON" -m loopskip.train_router --config "$ROUTER_CONFIG" "data.train=$OUT/train" "data.val=$OUT/val" \
      "router.hidden_dim=$HIDDEN" "router.proprio_dim=$PROPRIO" "router.mode=$MODE" "train.device=$DEVICE" \
      "epsilon_start=$EPSILON" "epsilon_end=$EPSILON" "output=$OUT/router_${MODE}_eps${EPSILON}"
  done
done
for FAMILY in skip loop; do
  GEARS='[0,1,2,3]'
  if [[ "$FAMILY" == loop ]]; then GEARS='[3,4,5,6]'; fi
  "$PYTHON" -m loopskip.train_router --config "$ROUTER_CONFIG" "data.train=$OUT/train" "data.val=$OUT/val" \
    "router.hidden_dim=$HIDDEN" "router.proprio_dim=$PROPRIO" "router.allowed_gears=$GEARS" "train.device=$DEVICE" "output=$OUT/router_$FAMILY"
done

