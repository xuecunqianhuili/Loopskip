#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
case "${1:-inspect}" in
  inspect) "$EASY" src/resume14.py inspect ;;
  resume) "$EASY" src/resume14.py resume ;;
  verify)
    "$EASY" src/preflight.py
    "$EASY" src/step0.py verify
    "$EASY" src/paths_review.py
    "$EASY" src/rev_history.py
    "$EASY" src/resume14.py verify
    "$EASY" src/rev_stats.py --verify
    if [[ -e results/b1_raw.json ]]; then "$EASY" src/b1_verify.py; "$EASY" src/timepairs.py; fi
    if [[ $(find results/off/core -name '???.npz' | wc -l) == 240 ]]; then
        "$EASY" src/offstats.py
        "$EASY" src/offverify.py
    else
        echo "Offline matrix incomplete"
        "$EASY" src/offverify.py --partial
    fi
    "$EASY" src/report14.py
    "$EASY" src/finish14.py
    ;;
  *) echo 'usage: bash reproduce_commands.sh inspect|resume|verify' >&2; exit 2 ;;
esac
