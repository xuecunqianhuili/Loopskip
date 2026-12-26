#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/jmguo/code/LooSkip/Agent/R15
case "${1:-status}" in
  status) cat STATUS.json ;;
  resume) exec bash launch.sh ;;
  attach) exec tmux -S "$PWD/run/tmux.sock" attach-session -t r15 ;;
  verify)
    sha256sum -c --quiet DONE
    source env.sh
    "$EASY" src/accept15.py --readonly
    ;;
  smoke-check)
    source env.sh
    "$EASY" src/accept15.py --smoke --readonly
    ;;
  *) echo "status | resume | attach | verify | smoke-check"; exit 2 ;;
esac
