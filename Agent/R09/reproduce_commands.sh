#!/usr/bin/env bash
# Run from the R09 copy. An existing contract cannot be replaced by this script.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
case "${1:-inspect}" in
  inspect)
    cat STATUS.json
    tail -10 logs/monitor.log
    test ! -f checks/final_validation.json || head -12 checks/final_validation.json ;;
  resume|start)
    # Independent session. The supervisor owns run.lock, the controller owns runtime/execution.lock.
    "$TRAIN" -c 'from lock09 import check; check()'
    exec setsid --wait "$TRAIN" src/monitor09.py >>logs/monitor.log 2>&1 ;;
  rearm)
    # Only after a fault has been diagnosed, with the original supervisor still holding run.lock.
    "$TRAIN" src/activate09.py ;;
  audit) "$TRAIN" src/cpu_audit09.py ;;
  verify)
    flags=()
    test -e results/b1.json || flags+=(--pending-b1)
    "$TRAIN" src/engineering09.py
    "$TRAIN" src/verify09.py "${flags[@]}"
    "$TRAIN" src/report09.py "${flags[@]}"
    sha256sum -c weights.sha256 ;;
  fresh)
    # Only in a clean R09 restoration, from archived source files and the original read-only assets.
    test ! -e run.lock && test ! -e plans/manifest.json && test ! -e runtime/ready.json || exit 2
    mkdir -p cache plans weights checkpoints/{C,F} recordings results review runtime
    "$TRAIN" -c 'from monitor09 import locked; g=locked()'
    "$EASY" src/devices.py map
    "$EASY" -c 'from task_inputs09 import task_inputs; from common import C,save; save(C/"eval_tasks.json",task_inputs())'
    "$TRAIN" src/history09.py
    "$TRAIN" src/asset09.py
    "$TRAIN" src/future09.py prepare
    "$TRAIN" review/recount_targets.py
    "$TRAIN" src/policy09.py
    "$TRAIN" src/sampling09.py
    "$TRAIN" src/deploy09.py inputs
    "$TRAIN" src/smoke09.py
    "$TRAIN" src/test_cpu09.py
    "$TRAIN" -c 'from restart09 import *; save(C/"cpu_interruption.json",interrupt(sorted((C/"cpu_roundtrip").glob("*.pt"))[-1]))'
    "$TRAIN" review/test_merge_cpu09.py
    "$TRAIN" review/test_gloo_cpu09.py
    ( unset CUBLAS_WORKSPACE_CONFIG
      "$EASY" src/test_eval09.py
      "$EASY" review/eval_faults09.py
      "$EASY" review/native_load09.py
      "$EASY" review/eval_cpu_resident.py
      "$EASY" review/test_step0_cpu09.py )
    "$TRAIN" src/test_stats09.py >logs/stats_history_test.log 2>&1
    "$TRAIN" -c 'from common import *; save(C/"stats_cpu_test.json",dict(status="PASS",scope="synthetic only",code_sha256={p:digest(OUT/"src"/p) for p in ["stats09.py","verify09.py","report09.py","test_stats09.py"]},log_sha256=digest(LOG/"stats_history_test.log")))'
    # Checkpointing is enabled in the signed policy. Optional shared-device parity check is in review/recompute09.py.
    "$TRAIN" src/lock09.py
    "$TRAIN" src/activate09.py
    exec bash reproduce_commands.sh resume ;;
  *) echo 'inspect | resume | rearm | audit | verify | fresh' >&2; exit 2 ;;
esac
# The controller logs every child launch, topology, process group and return code to logs/.
# GPU sequence: G0 single-frame VAE, step-zero native deployment, DDP gates and 16-batch calibration,
# fresh 12/6/6 groups for C and F, C then F formal, exports and clean loads, plan, six matrices, B1.
# Launch unattended with nohup bash reproduce_commands.sh resume </dev/null >>logs/launch.log 2>&1 &
