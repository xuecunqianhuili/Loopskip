#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
for regime in static2 static12 static42; do
    bash scripts/a800_train/run_stage1_elastic.sh "model.regime=$regime" "$@"
done
