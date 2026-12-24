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
    (source env.sh ""; python "$R/validate_training.py")
    (source env.sh ""; python "$R/audit.py")
    python compensation_audit.py
    python inspect_flips.py
    python archive.py ;;
  *) echo "hashes | resume | audit"; exit 2;;
esac
