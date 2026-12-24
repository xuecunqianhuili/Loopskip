#!/bin/bash
set -e
cd "$(dirname "$0")"
for pair in 1-32 2-8;do
  id=${pair%-*};student=${pair#*-}
  if [[ ! -f "raw/pre$student.json" ]];then
      (source env.sh "$id" "$id";exec timeout -k 15 450 python -u ../precheck.py --student "$student" --out "../raw/pre$student.json") >"logs/pre$student.log" 2>&1 || echo "$?" >"logs/pre$student.rc"
  fi
done
