#!/bin/bash
# Use only in this experiment's folder. All default operations are read-only.
set -e
cd "$(dirname "$0")"
case "${1:-hashes}" in
  hashes)
    python freeze.py
    python - <<'PY'
from freeze import *
a=json.loads((R/'manifest.json').read_text())
assert all(sha(R/k)==v for k,v in a['files'].items())
print(len(a['files']),'files verified')
PY
    ;;
  resume) exec bash resume.sh ;;
  audit)
    original=$PWD
    (source env.sh ""; python "$R/audit.py")
    if [[ -e compensation_audit.py ]];then python compensation_audit.py;else python route_audit.py;fi
    python inspect_flips.py
    python archive.py ;;
  *) echo "hashes | resume | audit"; exit 2;;
esac
