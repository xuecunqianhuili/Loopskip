#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/jmguo/code/LooSkip/Agent/R17
case "${1:---verify}" in
    --status) exec bash status.sh ;;
    --resume) exec bash launch.sh ;;
    --verify)
        test -s DONE || { bash status.sh; exit 1; }
        sha256sum --quiet -c DONE
        source ./env.sh
        "$EASY" -B src/native_check17.py --audit
        "$EASY" -B src/roots17.py audit
        "$EASY" -B src/goal_gripper17.py --audit
        "$EASY" -B src/recheck_roots17.py
        "$EASY" -B src/labels17.py --readonly
        "$EASY" -B src/audit_fit17.py --readonly
        "$EASY" -B src/history17.py --readonly
        "$EASY" -B src/audit_waves17.py --readonly
        "$EASY" -B src/latency17.py --verify
        "$EASY" -B src/report17.py --readonly
        "$EASY" -B src/audit_pairs17.py --readonly
        "$EASY" -B src/accept17.py --readonly
        ;;
    *) exit 64 ;;
esac
