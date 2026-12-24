#!/bin/bash
set -e
export R01_THREADS=6
source /home/jmguo/code/LooSkip/Agent/R01/env.sh
export XDG_CONFIG_HOME=$R/raw/bench/etc WANDB_MODE=disabled WAM_EVAL_GRAPHS=0 WAM_REUSE_ASSETS=0
mkdir -p "$XDG_CONFIG_HOME"
if [[ $1 == resume ]]; then
    nice -n 12 python "$R/bench_resume.py" "$2"
elif [[ $1 == export ]]; then
    shift
    nice -n 12 python "$R/bench_export.py" "$@"
elif [[ $1 == status ]]; then
    shift
    python "$R/bench_query.py" "$@"
else
    [[ $1 =~ ^[A-Za-z0-9_-]+$ && ! -e "$R/raw/bench/$1" && $2 =~ ^[12]$ && $3 =~ ^[0-9]+$ ]]
    sha256sum -c "$R/raw/bench/B1/source.sha256" "$R/raw/bench/framework.sha256"
    trap 'if [[ -d "$R/raw/bench/$1" && ! -e "$R/raw/bench/$1/source.sha256" ]]; then cp -n "$R/raw/bench/B1/source.sha256" "$R/raw/bench/$1/"; fi' EXIT
    nice -n 12 python -u -m r01_bench "$@"
fi
