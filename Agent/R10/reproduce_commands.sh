#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source ./env.sh
case "${1:-inspect}" in
  inspect) exec "$TRAIN" src/master10.py inspect ;;
  resume|eval|verify) exec setsid --wait "$TRAIN" src/master10.py "$1" ;;
  *) printf '%s\n' 'usage: bash reproduce_commands.sh {inspect|resume|eval|verify}' >&2; exit 2 ;;
esac
