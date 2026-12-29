#!/bin/bash
set -eu
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
exec "$PY" -Bu src/tick.py "$@"
