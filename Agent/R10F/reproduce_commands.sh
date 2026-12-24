#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source ./env.sh
case "${1:-inspect}" in
  inspect) exec "$TRAIN" src/masterf.py inspect ;;
  verify) exec "$TRAIN" src/dynamicmaster.py verify ;;
  resume|eval)
    nohup setsid --wait "$TRAIN" src/dynamicmaster.py "$1" </dev/null >>logs/dynamicmaster.log 2>&1 &
    echo "R10F $1 PID $!  日志 $PWD/logs/dynamicmaster.log" ;;
  *) echo "Usage $0 [inspect|resume|eval|verify]" >&2; exit 2 ;;
esac
