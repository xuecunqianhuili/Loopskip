#!/bin/bash
set -e
cd "$(dirname "$0")"
id=$1
source env.sh "$id" "$id"
exec timeout -k 20s 420s python -u "$R/smoke.py"
