#!/bin/bash
set -Eeuo pipefail
cd /home/jmguo/code/LooSkip/Agent/R21
source ./env.sh
case "${1:-verify}" in
 resume) exec bash launch.sh ;;
 verify)
   sha256sum --status -c DONE
   "$EASY" src/old21.py --readonly
   "$EASY" src/control_audit21.py --readonly
   "$EASY" src/history21.py --readonly
   "$EASY" src/labels21.py --readonly
   "$EASY" src/eval21.py audit_repeat --readonly
   "$EASY" src/latency21.py --verify
   "$EASY" src/report21.py --readonly
   "$EASY" src/final21.py --readonly
   sha256sum --status -c DONE
   echo 'All checks passed.' ;;
 reload) "$EASY" src/oncard.py "${2:?GPU index required}" src/fit21.py verify ;;
 *) exit 2 ;;
esac
