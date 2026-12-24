#!/usr/bin/env bash
set -euo pipefail
source /home/jmguo/code/LooSkip/Agent/R13A/src/base.sh
# The self-test deliberately terminates the supervisor after one durable episode.
# Only its reserved exit code causes the wrapper to enter the normal resume path.
while true; do
  rc=0
  "$PY" -u src/control.py "$@" || rc=$?
  if [[ $rc != 86 ]]; then exit "$rc"; fi
  set -- resume
done
