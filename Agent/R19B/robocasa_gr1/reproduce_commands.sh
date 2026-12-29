#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec ../reproduce_commands.sh "${1:-status}" "$(basename "$PWD")"
