#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
op=${1:-status}
domain=${2:-control}
if [[ "$domain" == robotwin ]]; then
  if [[ $op == status ]]; then cat robotwin/RETURN.md; exit 0; fi
  echo 'RoboTwin 已按用户要求暂停，所有启动、修复与自动重试入口关闭。' >&2
  exit 75
fi
source ./env.sh "$domain"

export CUDA_VISIBLE_DEVICES=''
case "$op" in
  status)
    if [[ $domain == control ]]; then cat RETURN.md; else cat "$D/RETURN.md"; fi
    ;;
  check) "$PY" -B src/statuscheck19.py ;;
  start)
    [[ $domain == control ]]
    if [[ -e control/COMPLETE.json ]]; then cat control/COMPLETE.json; exit 0; fi
    "$PY" -B - <<'PY'
from base19 import *
pid=owner(CONTROL/'controller.lock',held())
if pid:
    print('Active controller',pid)
else:
    with (B/'logs/controller.log').open('a') as f:
        j=subprocess.Popen([sys.executable,'-u','-B','src/daemon19.py'], cwd=B, stdin=subprocess.DEVNULL,
                           stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(80):
        pid=owner(CONTROL/'controller.lock',held())
        if pid:break
        time.sleep(.1)
    require(pid,'controller failed to acquire lease')
    print('Controller',pid)
PY
    ;;
  verify|repair|merge|reload|load|final)
    if [[ $domain == control ]]; then
      for d in robocasa_gr1; do bash "$B/reproduce_commands.sh" "$op" "$d"; done
    else
      if [[ $op == verify ]]; then
        "$PY" -B src/audit19.py verify
      elif [[ $op == load ]]; then
        "$PY" -B src/export19.py load
      else
        exec 9<control/controller.lock
        if ! flock -n 9; then echo '总控在运行，恢复与导出由现有总控负责。'; exit 75; fi
        if [[ $op == repair || $op == final ]]; then
          "$PY" -B src/audit19.py "$op"
        else
          "$PY" -B src/export19.py "$op"
        fi
      fi
    fi
    ;;
  *) echo 'usage: bash reproduce_commands.sh start|status|check|verify|repair|merge|reload|load|final [robocasa_gr1]' >&2; exit 2;;
esac
