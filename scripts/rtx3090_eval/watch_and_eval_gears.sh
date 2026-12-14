#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=${EVAL_GPUS:-0,1,2,3,4,5}
export MUJOCO_GL=egl
IFS=, read -ra cards <<< "$CUDA_VISIBLE_DEVICES"
source_dir=${SOURCE_DIR:-outputs/${BENCHMARK:-robomimic}/elastic}
result_dir=${RESULT_DIR:-outputs/rollouts}
mkdir -p "$result_dir/.watch"
shopt -s nullglob
while true; do
    for checkpoint in "$source_dir"/step_*.pt; do
        key=$(printf '%s\n' "$(stat -c '%n %i %y' "$checkpoint")" "$@" | sha256sum | cut -d' ' -f1)
        done_file="$result_dir/.watch/$key"
        [[ ! -e "$done_file" ]] || continue
        if torchrun --standalone --nproc_per_node="${#cards[@]}" -m loopskip.eval.parallel_rollout \
            --checkpoint "$checkpoint" --output "$result_dir" "$@"; then
            touch "$done_file"
        else
            echo "Evaluation failed for $checkpoint" >&2
            [[ ${ONCE:-0} == 0 ]] || exit 1
        fi
    done
    [[ ${ONCE:-0} == 0 ]] || break
    sleep "${INTERVAL:-60}"
done
