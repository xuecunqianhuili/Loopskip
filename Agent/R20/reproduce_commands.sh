#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
case "${1:-status}" in
 start|resume) exec ./launch.sh ;;
 status) exec ./launch.sh status ;;
 audit) exec ./launch.sh audit ;;
 demo) "$PY" -B src/demo.py verify; "$PY" -B src/demo_verify.py --all ;;
 training) "$PY" -B src/router_fit.py verify; "$PY" -B src/router_audit.py ;;
 simulation) "$PY" -B src/sim20.py verify ;;
 evaluation) "$PY" -B src/pairs20.py verify ;;
 timing) test -f checks/seal.json; exec ./launch.sh ;;
 *) echo "start | resume | status | audit | demo | training | simulation | evaluation | timing"; exit 2 ;;
esac
