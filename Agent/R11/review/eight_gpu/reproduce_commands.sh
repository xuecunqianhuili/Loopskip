#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source ./env.sh
case "${1:-inspect}" in
    inspect) exec "$EASY" src/master11.py inspect ;;
    eval|resume|verify) exec setsid --wait "$EASY" src/master11.py "$1" ;;
    *) echo 'usage: bash reproduce_commands.sh {inspect|resume|eval|verify}' >&2; exit 2 ;;
esac
