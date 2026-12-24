#!/bin/bash
# Run from any directory. All relative work belongs to Agent/R02.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
action=${1:-status}
case "$action" in
    start) exec bash "$here/launch.sh";;
    status) exec bash "$here/monitor.sh";;
esac
source "$here/env.sh"
case "$action" in
    check)
        python -m loopskip.wam.eval_libero --help >/dev/null
        (cd "$PARENT"; sha256sum -c "$R/raw/weights.sha256")
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_wam_harness.py tests/test_wam_throughput.py
        python ../stats_test.py
        python ../bench_tests.py
        python ../bench_pair_test.py
        ;;
    pilot|train|dev|test)
        [[ $(date +%s) -lt 1797376500 ]] || { echo 'R02 model window closed'; exit 2; }
        if tmux has-session -t '=R02-1797348145' 2>/dev/null;then echo 'Use scheduler progress instead of duplicate model jobs';exit 2;fi
        nice -n 12 python -u -m r02 "$action"
        ;;
    parity)
        [[ $(date +%s) -lt 1797376500 ]] || exit 2
        nice -n 12 python -u -m parity
        ;;
    dry-run)
        OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 python -m r02_bench --name dry_run --jobs "$R/cohorts/seed.json" --shards 2 --batch 2 --wait-ms 1500 --deadline 2026-12-16T07:35:00+08:00 --dry-run
        ;;
    evidence)
        # Read-only supervisor audit. No policy calls, queue changes, or new test selections.
        cd "$R"
        export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        nice -n 16 python audit_resets.py
        nice -n 16 python verify.py
        nice -n 16 python events.py
        nice -n 16 python tables.py
        [[ ! -f seal ]] || nice -n 16 python ledger_check.py
        ;;
    campaign|pacing|parallel)
        [[ $(date +%s) -lt 1797377700 ]] || exit 2
        if tmux has-session -t '=R02-1797348145' 2>/dev/null;then echo 'Existing tmux queue';exit 2;fi
        OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 nice -n 12 python -u "../$action.py"
        ;;
    resume)
        # Native recovery uses inherited flock. Completed task failures persist.
        [[ $(date +%s) -lt 1797377700 ]] || { echo 'Dispatch is closed';exit 2; }
        if tmux has-session -t '=R02-1797348145' 2>/dev/null;then echo 'Existing tmux queue';exit 2;fi
        name=${2:?R02 eval name}
        [[ "$name" =~ ^(cal|main|ext|jointfull|rescue|pair)[a-zA-Z0-9_.-]+$ ]] || exit 2
        [[ -e "$R/raw/bench/$name/plan.json" ]] || exit 2
        OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 nice -n 12 python -u -m r02_bench --name "$name" --resume --deadline 2026-12-16T07:35:00+08:00
        ;;
    inspect) python -m r02_bench --name "${2:?eval name}" --status;;
    export-one) python -m r02_bench --name "${2:?eval name}" --export;;
    export)
        export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        nice -n 16 python ../export.py --recheck
        nice -n 16 python ../verify.py
        nice -n 16 python ../events.py
        nice -n 16 python ../tables.py
        ;;
    index) nice -n 16 python ../manifest_builder.py;;
    *) echo 'start | status | check | pilot | train | dev | test | parity | dry-run | campaign | pacing | parallel | resume NAME | inspect NAME | export-one NAME | export | evidence | index';exit 2;;
esac
