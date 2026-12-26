#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/jmguo/code/LooSkip/Agent/R17
source env.sh
"$EASY" -B -c 'from common import read,digest;assert all(digest(k)==h for k,h in read("plans/native.release").items())'
"$EASY" -B -u src/native_check17.py --workers 4 </dev/null
echo PASS
