#!/bin/bash
set -u
cd "$(dirname "$0")"
for gpu in 1 2 3 4 5;do
 if [[ -e "raw/smoke_$gpu.json" ]];then continue;fi
 while [[ ! -f raw/smoke_0.json ]]; do
   if [[ -f logs/smoke0.rc ]]; then exit 2;fi
   sleep 5
 done
 ( bash one.sh "$gpu" >"logs/smoke$gpu.log" 2>&1;echo $? >"logs/smoke$gpu.rc" ) &
 sleep 48
done
wait
