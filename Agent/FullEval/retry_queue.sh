#!/bin/bash
set -u
cd "$(dirname "$0")"
for gpu in 2 3 4 5; do
  while [[ ! -f logs/smoke${gpu}.rc ]]; do sleep 5;done
  [[ ! -s raw/smoke_${gpu}.json ]] || continue
  date;echo "smoke retry $gpu"
  bash retry_smoke.sh "$gpu"; echo "$?"
done
