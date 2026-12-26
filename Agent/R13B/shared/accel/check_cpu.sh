#!/usr/bin/env bash
set -euo pipefail
base="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$base/../env.sh" shared
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset R13B_TEST_TREE
EVAL="$OUT/shared/eval"
nice -n 15 "$PY" "$EVAL/tests/schedulecpu.py"
(source "$OUT/shared/env.sh" robocasa_gr1 && CUDA_VISIBLE_DEVICES="" nice -n 15 "$PY" "$base/tests/test_host.py")
for bench in robocasa_gr1 robotwin; do
  (
    source "$OUT/shared/env.sh" "$bench"
    export CUDA_VISIBLE_DEVICES=''
    nice -n 15 "$PY" "$EVAL/run.py" --help >/dev/null
    nice -n 15 "$PY" "$EVAL/tests/native_schema.py"
    nice -n 15 "$PY" "$EVAL/tests/evalprobe.py"
    nice -n 15 "$PY" "$EVAL/tests/evalcpu.py"
    nice -n 15 "$PY" "$base/tests/test_adapter.py" "$EVAL"
    if [[ "${1:-}" == --weights ]]; then
      nice -n 17 ionice -c 3 "$PY" "$base/tests/test_offline_e.py" "$EVAL"
    fi
  )
done
