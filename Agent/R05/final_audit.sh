#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
printf '%s\n' "$(TZ=Asia/Shanghai date '+%F %T %Z')" >logs/audit_verified.start
(
 source env.sh ""
 cd "$R"
 printf '%s\n' E1 E2 E3 A B C D E F G H I | xargs -n 1 -P 3 python -u -c 'import audit,sys; audit.checked(sys.argv[1])'
 python -u audit.py tables
 python verify_order.py
)
