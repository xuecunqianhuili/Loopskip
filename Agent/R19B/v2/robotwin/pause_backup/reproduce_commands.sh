#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
domain=$(basename "$PWD")
if [[ ${1:-status} == start ]]; then exec bash ../reproduce_commands.sh start; fi
exec bash ../reproduce_commands.sh "${1:-status}" "$domain"
