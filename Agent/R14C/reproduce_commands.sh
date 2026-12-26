#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
case "${1:-inspect}" in
  inspect|report)
    "$EASY" src/report_c.py
    cat STATUS.json
    ;;
  resume)
    if [[ -f checks/acceptance.json ]]; then "$EASY" src/report_c.py; exit 0; fi
    if ! flock -n runtime/keeper.lock true; then "$EASY" src/report_c.py; exit 0; fi
    "$EASY" src/preflight.py
    "$EASY" src/pathcheck.py
    "$EASY" src/seal.py
    "$EASY" -c 'from controller import verify;verify()'
    nohup setsid "$EASY" src/keeper.py >>logs/keeper.log 2>&1 </dev/null &
    echo "R14C supervisor $!"
    ;;
  verify)
    exec 9>runtime/verify.lock
    flock -n 9
    for file in results/{BS5-90,BS2-42}/run.json checks/bench/all.json; do
      if [[ ! -f "$file" ]]; then echo "Pending $file"; exit 75; fi
    done
    "$EASY" src/preflight.py
    "$EASY" src/pathcheck.py
    "$EASY" src/seal.py
    "$EASY" src/step0c.py verify
    "$EASY" src/audit_c.py &
    audit_pid=$!
    "$EASY" src/stats_c.py --verify &
    stats_pid=$!
    "$EASY" src/bench_verify.py &
    bench_pid=$!
    status=0
    for worker_pid in "$audit_pid" "$stats_pid" "$bench_pid"; do
      wait "$worker_pid" || status=1
    done
    if [[ "$status" != 0 ]]; then exit 1; fi
    "$EASY" src/accept_c.py
    ;;
  *) echo 'usage: bash reproduce_commands.sh inspect|resume|report|verify';exit 2 ;;
esac
