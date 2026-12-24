#!/usr/bin/env bash
# CPU setup only. Never run _install.sh or update_embodiment_config_path.py on shared storage.
set -euo pipefail
export OUT=$(cd "$(dirname "$0")/.." && pwd)
cd "$OUT"
export CUDA_VISIBLE_DEVICES="" REPO=$(cd ../.. && pwd)
source src/twin_env.sh
V="$OUT/vendor/twin"
R=/home/shared/RoboSIM/RoboTwin/simulator
C=d64c4b005459db10c5dd867d8b30a87d5bda9bdb
REV=bf44be51cf5717a5595ce59447f2cf5263d2aa95
OFF=$REPO/third_git/LoopedWAM/experiments/robotwin
AS="$V/assets-3dc3b798668feb99ac61cc9086d84cbcc3d79186"
mkdir -p "$V"
exec 9>"$TMPDIR/setup.lock"
flock -n 9 || { echo "RoboTwin setup already active"; exit 1; }
if [[ ! -x "$VIRTUAL_ENV/bin/python" ]]; then
  /home/jmguo/miniconda3/envs/loopskip/bin/python -m venv --system-site-packages "$VIRTUAL_ENV"
fi
[[ $(python -c 'import sys; print(sys.prefix)') == "$VIRTUAL_ENV" ]]
if ! [[ -d "$TWIN_ROOT/.git" ]]; then git init -q "$TWIN_ROOT"; fi
if ! git -C "$TWIN_ROOT" cat-file -e "$REV^{commit}" 2>/dev/null; then
  git -C "$TWIN_ROOT" fetch --depth=1 https://github.com/RoboTwin-Platform/RoboTwin.git "$REV"
fi
if ! git -C "$TWIN_ROOT" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$TWIN_ROOT" checkout --detach "$REV"
fi
[[ $(git -C "$TWIN_ROOT" rev-parse HEAD) == "$REV" ]]
if git -C "$TWIN_ROOT" apply --check "$OFF/robotwin_eval.patch" 2>/dev/null; then
  git -C "$TWIN_ROOT" apply "$OFF/robotwin_eval.patch"
fi
git -C "$TWIN_ROOT" apply --reverse --check "$OFF/robotwin_eval.patch"
git -C "$TWIN_ROOT" diff HEAD --binary >review/twin_applied.diff
cmp "$OFF/robotwin_eval.patch" review/twin_applied.diff
copylink() {
  if [[ ! -e "$2" && ! -L "$2" ]]; then ln -s "$1" "$2"; fi
  [[ $(readlink -f "$2") == "$(readlink -f "$1")" ]]
}
copylink "$OFF/loopedwam_policy" "$TWIN_ROOT/policy/loopedwam_policy"
if [[ "${1:-}" != "--finalize" ]]; then
  python src/twin_assets.py
fi
for item in embodiments objects background_texture; do
  test -s "$AS/$item.sha256"
  copylink "$AS/$item" "$TWIN_ROOT/assets/$item"
done
if [[ ! -e "$AS/embodiments/aloha-agilex/curobo_left.yml" || ! -e "$AS/embodiments/aloha-agilex/curobo_right.yml" ]]; then
  (cd "$TWIN_ROOT" && python script/update_embodiment_config_path.py </dev/null)
fi
python - <<'PYCFG'
import os
from pathlib import Path
root=os.environ['TWIN_ROOT']
for f in (Path(root)/'assets/embodiments').rglob('*_tmp.yml'):
    target=f.with_name(f.name.replace('_tmp.yml','.yml'))
    expected=f.read_text().replace('${ASSETS_PATH}',root).replace('$ASSETS_PATH',root)
    if expected!=target.read_text(): raise RuntimeError(f'altered embodiment config {target}')
PYCFG
cmp "$TWIN_ROOT/task_config/_eval_step_limit.yml" "$OUT/review/r13_steps.yml"
python - <<'PY'
from pathlib import Path
import json,yaml
p=Path('vendor/twin/RoboTwin/task_config/_eval_step_limit.yml')
names=list(yaml.safe_load(p.read_text()))
assert len(names)==50
target=Path('plans/twin_tasks.json')
if target.exists(): assert json.loads(target.read_text())==names
else:
 tmp=target.with_suffix('.tmp')
 tmp.write_text(json.dumps(names,indent=2)+'\n')
 tmp.replace(target)
PY
if [[ "${1:-}" == "--finalize" ]]; then exit 0; fi
(
  unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
  export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
  python src/twin_download.py
  python -m pip install --no-deps "$XDG_CACHE_HOME"/wheels/*.whl
  python -m pip install -c review/twin_venv.txt -r src/twin_requirements.txt
)
SP="$VIRTUAL_ENV/lib/python3.10/site-packages"
if grep -q 'open(urdf_file, "r")' "$SP/sapien/wrapper/urdf_loader.py"; then
 sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "$SP/sapien/wrapper/urdf_loader.py"
fi
if grep -q 'or collide or not within_joint_limit' "$SP/mplib/planner.py"; then
 sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "$SP/mplib/planner.py"
fi
if ! [[ -d "$V/curobo" ]]; then
  D=$(mktemp -d "$TMPDIR/curobo.XXXXXXXX")
  git --git-dir="$R/envs/curobo/.git" archive "$C" | tar -x -C "$D"
  mv "$D" "$V/curobo"
fi
if ! python -c 'from importlib.metadata import version; assert version("nvidia_curobo")=="0.7.8"' 2>/dev/null; then
  export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=3 SETUPTOOLS_SCM_PRETEND_VERSION=0.7.8 CUDA_HOME=/usr/local/cuda
  nice -n 10 python -m pip install --no-build-isolation --no-deps "$V/curobo"
fi
python src/twin_runtime.py
