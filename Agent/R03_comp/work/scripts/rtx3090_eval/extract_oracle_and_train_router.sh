#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=${ROUTER_GPU:-6}
config="stage2_router_${BENCHMARK:-robomimic}"
python -m loopskip.stage2 --config-name "$config" operation=extract "$@"
for mode in joint state skip loop; do
    for scale in ${EPSILONS:-default}; do
        extra=()
        if [[ "$scale" != default ]]; then
            extra=("epsilon=[$scale,$scale]" "tag=_eps$scale")
        fi
        python -m loopskip.stage2 --config-name "$config" operation=fit mode="$mode" "$@" "${extra[@]}"
    done
done
