#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/jmguo/code/LooSkip/Agent/R13B
mode=${1:-inspect}
bench=${2:-both}
case "$bench" in
    both) domains=(robocasa_gr1 robotwin) ;;
    robocasa_gr1|robotwin) domains=("$bench") ;;
    *) echo "usage: $0 inspect|prepare|train|resume|merge|eval|verify|baseline robocasa_gr1|robotwin|both"; exit 2 ;;
esac
if [[ "$mode" == inspect ]];then
    bash "$ROOT/shared/src/inspect.sh" shared
fi
if [[ "$mode" == prepare || "$mode" == resume || "$mode" == train || "$mode" == eval || "$mode" == merge ]];then
    (
        source "$ROOT/shared/env.sh" shared
        if flock -n run/status.lock true; then
            setsid -f "$PY" "$OUT/shared/src/live13.py" >>logs/live.log 2>&1 </dev/null
        fi
    )
fi
process_domain() (
    source "$ROOT/shared/env.sh" "$1"
    # Use the separately signed terminal Twin evaluation. The stopped legacy
    # controller must never take the same endpoint or release another worker.
    if [[ "$BENCH" == robotwin && -s "$D/recovery/run/eval_F.json" ]]; then
        case "$mode" in
          resume|eval) exec "$D/recovery/reproduce_commands.sh" "$mode" ;;
          verify) exec "$PY" "$D/recovery/verify_all.py" ;;
        esac
    fi
    case "$mode" in
      inspect) bash "$OUT/shared/src/inspect.sh" "$1"; "$PY" "$OUT/shared/src/live13.py" once;cat STATUS.json ;;
      verify) exec "$PY" "$OUT/shared/src/verify13.py" ;;
      baseline) exec "$PY" "$OUT/shared/eval/run.py" baseline ;;
      prepare|train|resume|merge|eval)
        if ! flock -n run/super.lock true; then
            printf '%s existing process %s\n' "$BENCH" "$(cat run/super.pid)"
            exit 0
        fi
        if [[ $mode == merge || $mode == eval ]]; then test -s checkpoints/ema_10850.ok;fi
        file="$D/logs/super-$(date +%s%N).log"
        setsid -f "$PY" "$OUT/shared/src/super13.py" "$mode" </dev/null >"$file" 2>&1
        sleep 1
        printf '%s %s %s\n' "$BENCH" "$(cat run/super.pid)" "$file"
        if ! flock -n run/super.lock true;then exit 0;fi
        tail -n 12 "$file"; [[ "$(grep -c Traceback "$file" || true)" == 0 ]]
        ;;
      *) echo "inspect | prepare | train | resume | merge | eval | verify | baseline"; exit 2;;
    esac
)
pids=()
for b in "${domains[@]}"; do process_domain "$b" & pids+=("$!");done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=$?;done
exit "$rc"
