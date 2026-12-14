#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=${PROFILE_GPU:-7}
python -m loopskip.eval.latency_profiler --backend graph "$@"
