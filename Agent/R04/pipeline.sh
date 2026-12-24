#!/bin/bash
set -e
cd "$(dirname "$0")"
exec 9>raw/pipeline.lock
flock -n 9
if [[ ! -s raw/P1.done ]];then
    python freeze.py P1
    python -u supervise.py P1 0 1 2 3 4 5 6
    date +%s >raw/P1.done
    tmux wait-for -S R04_P1
fi
bash next.sh
