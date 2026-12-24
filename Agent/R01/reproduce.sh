#!/usr/bin/env bash
# 只读核验为默认动作。新闭环只能使用互异的新队列名。无 GPU。
set -eo pipefail
source /home/jmguo/code/LooSkip/Agent/R01/env.sh
# env.sh 已 cd 到隔离工程、激活 easywam，并 source scripts/wam_libero/harness_env.sh
case "${1:-audit}" in
  audit)
    python -m loopskip.wam.eval_libero --help >/dev/null
    python -c 'import vla_eval,loopskip.wam.eval_libero as e;print(vla_eval.__file__,vla_eval.__version__,e.__file__)'
    (cd "$PARENT"; sha256sum -c "$R/raw/weights.sha256")
    sha256sum -c "$R/raw/bench/B1/source.sha256" "$R/raw/bench/framework.sha256"
    python ../history03.py
    python ../original.py
    python ../crosscheck.py
    python ../pair_index.py
    python ../review_check.py | diff - "$R/raw/review_intervals.csv"
    bash ../bench.sh status B1 B2 B1warm
    ;;
  status) python ../original.py; bash ../bench.sh status B1 B2 B1warm ;;
  unit) OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 17 python -m pytest -q tests/test_wam_harness.py tests/test_wam_throughput.py tests/test_wam_acceleration.py ;;
  split) nice -n 16 python ../split.py ;;
  single) bash ../bench.sh "${2:?new reference tag}" 1 0 ;;
  parallel) bash ../bench.sh "${2:?new parallel tag}" 2 1500 ;;
  resume) bash ../bench.sh resume "${2:?existing queue tag}" ;;
  export) shift; if (($#==0)); then set -- B1 B2 B1warm; fi; bash ../bench.sh export "$@" ;;
  offline)
    # In a fresh subdirectory only. Keep the pinned imports and read-only input mounts.
    base="$R"
    export R=$(mktemp -d "$base/raw/recheck-XXXXXXXX")
    mkdir "$R/work" "$R/raw"
    cp "$base"/{split.json,hypothesis.md} "$R/"
    cp "$base/raw/weights.sha256" "$R/raw/"
    cp "$base"/work/{r01,parity,analysis,margin,summarize,match_epoch}.py "$R/work/"
    cp "$base"/rejected/route.py "$R/work/"
    git show frozen-probe:policy_probe.py > "$R/work/policy_probe.py"
    for name in third_git checkpoints data loopskip; do ln -s "$base/work/$name" "$R/work/$name"; done
    cd "$R/work"
    export PYTHONPATH="$PWD:$PYTHONPATH"
    echo "$R"
    for group in old bridge dev; do nice -n 15 python -u r01.py "$group"; done
    nice -n 15 python route.py freeze
    nice -n 15 python -u r01.py test
    for f in parity policy_probe match_epoch margin analysis; do nice -n 15 python -u "$f.py"; done
    # The original timing used two staggered workers for each split.
    # nice -n 15 python -u r01.py dev 0 8 & nice -n 15 python -u r01.py dev 4 8 & wait
    # nice -n 15 python -u r01.py test 0 8 & nice -n 15 python -u r01.py test 4 8 & wait
    ;;
  *) echo 'audit | status | unit | split | offline | single NEW | parallel NEW | resume TAG | export [TAGS]' >&2; exit 2 ;;
esac
