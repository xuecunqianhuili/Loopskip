#!/bin/bash
set -e
cd "$(dirname "$0")"
names=("$@")
source env.sh "" 0
exec python -u "$R/complete.py" "${names[@]}"
