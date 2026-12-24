#!/usr/bin/env bash
# All products stay next to this file. Existing milestones are never overwritten.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
case "${1:-inspect}" in
  inspect)
    date -u
    tmux list-panes -s -t r08_h8e8 -F '#S:#I.#P #{pane_current_command}' || true
    for f in logs/pipeline.json logs/train_live.json logs/process.json logs/last_health.json logs/early_queue.json; do
      if [[ -f "$f" ]]; then cat "$f"; fi
    done
    for f in logs/gate1.log logs/ruler.log logs/train.log logs/early_n5.log logs/matrix.log logs/verify.log; do
      if [[ -s "$f" ]]; then tail -n 3 "$f"; fi
    done ;;
  early)
    test -n "${TMUX:-}"
    test "$(tmux display-message -p -t "$TMUX_PANE" '#S')" = r08_h8e8
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    exec "$TRAIN" src/early08.py >>logs/early_n5.log 2>&1 ;;
  early-status)
    exec "$TRAIN" src/early_status.py ;;
  verify-interim)
    exec "$TRAIN" src/interim08.py verify "${2:-20}" ;;
  verify)
    export CUDA_VISIBLE_DEVICES=""
    if [[ -s summary_metrics.json ]]; then
      milestone=$("$TRAIN" -c 'from common import OUT,read; d=read(OUT/"summary_metrics.json"); print(d["milestone"] if d.get("status")=="INTERIM" else "")')
      if [[ -n "$milestone" ]]; then
        echo "Verifying the interim H8 N5 report through epoch $milestone only."
        exec "$TRAIN" src/interim08.py verify "$milestone"
      fi
    fi
    exec "$TRAIN" src/report08.py verify ;;
  fresh)
    # Only for an empty R08 directory restored from code_diff.patch.
    test -n "${TMUX:-}"
    test ! -e checks/gate0.json && test ! -e train_metrics.csv && test ! -e manifest.json || exit 2
    mkdir -p weights checkpoints plans recordings results review
    { date -u; df -h .; nvidia-smi; } >logs/initial.txt
    sha256sum ../../checkpoints/LoopedWAM/libero/LoopedWAM-E/{policy.pt,dataset_stats.json} >checks/official.sha256
    "$TRAIN" src/precheck.py >logs/precheck.log 2>&1
    "$TRAIN" src/cache_check.py >logs/data.log 2>&1
    "$EASY" src/check_tasks.py >>logs/data.log 2>&1
    "$TRAIN" src/data08.py >>logs/data.log 2>&1
    "$TRAIN" src/bench_inputs.py >>logs/data.log 2>&1
    "$TRAIN" src/gate0.py >logs/gate0.log 2>&1
    exec bash reproduce_commands.sh run ;;
  run|resume)
    test -n "${TMUX:-}"
    test "$(tmux display-message -p '#S')" = r08_h8e8
    if [[ ! -e code_diff.patch ]]; then "$TRAIN" src/code_patch.py; fi
    exec "$TRAIN" src/pipeline08.py >>logs/pipeline.log 2>&1 ;;
  *)
    echo "Usage: bash reproduce_commands.sh {inspect|early|early-status|verify-interim [20|30]|verify|fresh|run|resume}" >&2
    exit 2 ;;
esac
# From this directory, launch with tmux new-session -s r08_h8e8 'bash reproduce_commands.sh fresh'
# or run bash reproduce_commands.sh resume inside the existing session after an interruption.
# pipeline08.py uses $TRAIN -m torch.distributed.run --standalone --nproc_per_node=8 src/train08.py
# successively with dry, save, reload, train. Each rank sees only physical GPU UUIDs 0–7.
# src/eval08.py gate1 checks/tmp_ckpt_test/ema.pt tests the standalone export in easywam.
# src/ruler08.py locks the 20+20 Long trials. src/eval08.py matrix runs 6 settings and ep15,
# then profiles GPU 0. src/report08.py final generates the archive and verify replays it on CPU.
# Once ep10/15/20 weights exist, the optional early queue can run during training.
# tmux new-window -d -t r08_h8e8 -n early_n5 -c "$PWD" 'bash reproduce_commands.sh early'
# bash reproduce_commands.sh early-status
# Both controllers share a lock. Existing trial results are validated and reused.
# After the early queue has finished, publish a report with "$TRAIN" src/interim08.py publish 20.
# At the end of training the controller prioritizes ep30 N5 and refreshes the report,
# then completes both official controls, N2, timings, final report and CPU verification.
