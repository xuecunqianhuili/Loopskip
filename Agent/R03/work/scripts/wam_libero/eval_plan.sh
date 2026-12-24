# Source from the project root. Keep the queue in a private file for this invocation.
wam_plan_start() {
    if [[ ${WAM_REUSE_WORKERS:-0} == 1 ]]; then
        mkdir -p outputs/wam_runs/plans
        wam_plan=$(mktemp outputs/wam_runs/plans/eval.XXXXXXXX.jsonl)
    else
        wam_plan=""
    fi
}

wam_plan_add() {
    if [[ -n "$wam_plan" ]]; then
        python -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@" >> "$wam_plan"
    else
        python -m loopskip.wam.eval_libero "$@"
    fi
}

wam_plan_finish() {
    if [[ -s "$wam_plan" ]]; then
        echo "Running resident GPU workers from $wam_plan"
        python -m loopskip.wam.eval_libero --plan "$wam_plan"
    fi
}
