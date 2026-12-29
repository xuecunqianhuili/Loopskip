#!/usr/bin/env bash
set -euo pipefail
cd /home/jmguo/code/LooSkip/Agent/R21B
source env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
verify_r21b() { nice -n 16 "$EASY" "$@"; }
if test -f DONE; then sha256sum --status -c DONE; fi
verify_r21b src/diagnose.py --readonly
verify_r21b src/denseb.py --readonly
verify_r21b src/simb.py --readonly
verify_r21b src/independentb.py --readonly
if test -s dev/timing/C1+C2+C3+C4/latency.json; then verify_r21b src/timeb.py --dev C1 C2 C3 C4 --verify; fi
if test -e checks/independent_dev.json; then verify_r21b src/verify_waves.py --stage dev --readonly; fi
if test -e checks/independent_independent.json; then verify_r21b src/verify_waves.py --stage independent --readonly; fi
if test -s plans/finalists.json; then verify_r21b src/comparison.py select --readonly; fi
if test -s plans/run.json; then verify_r21b src/freeze.py check --readonly; verify_r21b src/independent_fit.py --readonly; fi
if test -s checks/repeat.json; then verify_r21b src/evalb.py audit_repeat --readonly; fi
if test -s results/latency.json; then verify_r21b src/timeb.py --verify; fi
if test -s results/summary.json; then
 verify_r21b src/aggregateb.py --readonly
 verify_r21b src/verify_waves.py --stage formal --readonly
 verify_r21b src/crosscheck.py --readonly
 verify_r21b src/variation.py --formal --readonly
fi
if test -s DONE; then verify_r21b src/dispatch_report.py --readonly; verify_r21b src/reportb.py --verify; else echo 'Partial archive, final verification pending'; fi
