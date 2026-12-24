#!/bin/bash
set -e
cd "$(dirname "$0")"
(source env.sh ""; python "$R/features.py" plan)
(source env.sh 3; python "$R/features.py" 0 2) >>logs/extract0.log 2>&1 &
a=$!
(source env.sh 7; python "$R/features.py" 1 2) >>logs/extract1.log 2>&1 &
b=$!
rc=0
wait "$a" || rc=$?
wait "$b" || rc=$?
echo "$rc" >logs/extract.rc
exit "$rc"
