#!/usr/bin/env bash
set -Eeuo pipefail
export CUDA_VISIBLE_DEVICES=""
source /home/jmguo/code/LooSkip/Agent/R18A/env.sh
case "${1:-}" in
  --verify) exec /bin/bash ./run_all.sh --verify ;;
  "") exec /bin/bash ./run_all.sh ;;
  *) exit 64 ;;
esac
