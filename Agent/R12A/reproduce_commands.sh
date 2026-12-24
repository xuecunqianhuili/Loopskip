#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
case "${1:-inspect}" in
  inspect) exec python -B src/watch12.py inspect ;;
  resume)
    if ! flock -n runtime/supervisor.lock true; then exec python -B src/watch12.py inspect; fi
    nohup setsid nice -n 12 ionice -c3 python -B src/watch12.py resume >>logs/supervisor.log 2>&1 </dev/null &
    sleep 1
    exec python -B src/watch12.py inspect ;;
  finalize) exec nice -n 12 ionice -c3 python -B src/watch12.py finalize ;;
  verify|selftest) exec nice -n 12 ionice -c3 python -B src/review12.py "$1" ;;
  *) printf '%s\n' 'inspect | resume | finalize | verify | selftest' >&2; exit 2 ;;
esac
