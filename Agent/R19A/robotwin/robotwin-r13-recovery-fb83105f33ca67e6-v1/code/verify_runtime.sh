#!/usr/bin/env bash
# CPU-only repeat of verify/initial.log. Never updates the original receipt.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export HERE=$PWD A="$(cd ../../R13A && pwd)" REPO="$(cd ../../.. && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 GIT_OPTIONAL_LOCKS=0 CUDA_VISIBLE_DEVICES='' BENCH=robotwin
export HOME=$HERE/verify/home TMPDIR=$HERE/verify/tmp
export XDG_CACHE_HOME=$HOME/cache
mkdir -p "$HOME" "$TMPDIR"
date -u
"$A/env/twin/bin/python" -B "$A/../R13B/robotwin/recovery/eval_lease/check_runtime.py"
git -C "$REPO/third_git/LoopedWAM" rev-parse HEAD
git -C "$REPO/third_git/LoopedWAM" diff --exit-code --stat HEAD
python -B - <<'PY'
import protocol as p
source, rows = p.layout()
doc = p.evidence(source)
for key in ('checkpoint','statistics'):
    item = doc['official_E'][key]
    p.check(p.sha(p.Path(item['path'])) == item['sha256'], key)
    print(item['sha256'], item['path'])
p.check(p.sha(p.A/'review/wan.sha256') == source['native']['wan'], 'WAN manifest')
PY
(cd "$REPO/checkpoints/Wan2.1-T2V-1.3B" && sha256sum -c "$A/review/wan.sha256")
(
    cd "$A/vendor/twin/assets-3dc3b798668feb99ac61cc9086d84cbcc3d79186"
    for file in background_texture.sha256 embodiments.sha256 objects.sha256; do
        echo "$file"
        sha256sum -c "$file" --quiet
    done
)
date -u
