# Loaded after env.sh, only for the updated 19:00 scope.
case "${1:-inspect}" in
  inspect)
    "$EASY" src/monitor14.py
    cat checks/acceptance_1900.json
    nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv
    ;;
  resume) "$EASY" src/resume1900.py ;;
  rebuild) "$EASY" src/rebuild1900.py "${2:?unique output name required}" ;;
  verify)
    exec 9>runtime/verify.lock
    flock -n 9
    sha256sum -c plans/update_1900.sha256
    "$EASY" src/preflight.py
    "$EASY" src/seal.py
    "$EASY" src/pathcheck.py
    "$EASY" src/audit1900.py --fresh
    if [[ -s checks/bench.json ]]; then "$EASY" src/bench_verify.py; else "$EASY" src/bench_verify.py --b1-only; fi
    "$EASY" src/verify1900.py
    ;;
  report)
    "$EASY" src/edition1900.py
    if [[ -f src/final1900.py && -e checks/acceptance_1900.json ]]; then "$EASY" src/final1900.py; fi
    ;;
  *) echo 'R14B 19:00 scope: inspect | resume | verify | report | rebuild NAME' >&2; exit 2 ;;
esac
