#!/usr/bin/env bash
# 在原工作目录安全接续或只读核验。已通过的正式逻辑波不重复运行。
set -Eeuo pipefail
cd /home/jmguo/code/LooSkip/Agent/R16
case "${1:-resume}" in
resume) exec bash launch.sh ;;
verify)
    source env.sh
    sha256sum --quiet -c DONE
    "$EASY" -B src/fill16.py audit
    "$EASY" -B src/audit_train16.py
    "$EASY" -B src/audit_pairs16.py --readonly
    "$EASY" -B src/latency16.py --verify
    "$EASY" -B src/accept16.py --readonly
    sha256sum --quiet -c DONE
    ;;
status) cat STATUS.json ;;
*) echo 'Usage: bash reproduce_commands.sh [resume|verify|status]' >&2; exit 2;;
esac
