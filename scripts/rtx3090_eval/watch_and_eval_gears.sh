#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PYTHON="${PYTHON:-python}"
CHECKPOINT_DIR="${1:?checkpoint directory required}"
read -r -a DEVICES <<< "${DEVICES:-cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5}"
while true; do
  shopt -s nullglob
  for CHECKPOINT in "$CHECKPOINT_DIR"/step_*.pt; do
    NAME="$(basename -- "$CHECKPOINT" .pt)"
    OUT="${OUTPUT_ROOT:-outputs/rollouts}/$NAME"
    if [[ -f "$OUT/.complete" ]]; then continue; fi
    if "$PYTHON" -m loopskip.eval.parallel_rollout --checkpoint "$CHECKPOINT" --output "$OUT" \
       --devices "${DEVICES[@]}" --episodes "${EPISODES:-50}" --retry-errors; then
      touch "$OUT/.complete"
      "$PYTHON" -m loopskip.eval.report "$OUT" --output "$OUT/report"
    else
      echo "Evaluation incomplete: $CHECKPOINT; inspect episode errors in $OUT" >&2
      exit 1
    fi
  done
  if [[ "${WATCH:-0}" != 1 ]]; then break; fi
  sleep "${POLL_SECONDS:-30}"
done

