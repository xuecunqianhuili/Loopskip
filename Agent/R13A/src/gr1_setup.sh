#!/usr/bin/env bash
# Pinned isolated installation. Upstream install scripts are reference only.
set -euo pipefail
umask 077
ulimit -c 0
source "$(dirname "${BASH_SOURCE[0]}")/gr1_env.sh"
cd "$OUT"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" vendor/gr1 env checks logs
exec 9>"$TMPDIR/setup.lock"
flock -n 9 || { echo 'GR1 setup already running' >&2; exit 75; }
export CUDA_VISIBLE_DEVICES='' GIT_OPTIONAL_LOCKS=0 PIP_DISABLE_PIP_VERSION_CHECK=1
unset MUJOCO_EGL_DEVICE_ID
export PIP_INDEX_URL="${GR1_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
PY310=/home/jmguo/miniconda3/envs/loopskip/bin/python
E="$OUT/env/gr1"
repro_checkout(){
    local org=$1 repo=$2 rev=$3
    local dst="$OUT/vendor/gr1/$repo"
    if [[ ! -d "$dst/.git" ]]; then
        git init -q "$dst"
        git -C "$dst" remote add origin "https://github.com/$org/$repo.git"
    fi
    if ! git -C "$dst" rev-parse --verify HEAD &>/dev/null; then
        git -C "$dst" fetch --depth=1 origin "$rev"
        git -C "$dst" checkout --detach FETCH_HEAD
    fi
    [[ "$(git -C "$dst" rev-parse HEAD)" == "$rev" ]]
}
repro_checkout robocasa robocasa-gr1-tabletop-tasks 4840e671596f93ca03651524b9f72ffb1aadfeff
repro_checkout starVLA starVLA 13d8ad43eb4128554c57227507055ecf9c3a62a2
echo '02ba0f60a28aa1691e4e8ffa11278041d5bfe2a38f9a67615155b6f9f5a3ec71  review/gr1_robosuite_tree.json' | sha256sum -c -
"$PY310" src/gr1_sources.py
[[ -x "$E/bin/python" ]] || "$PY310" -m venv "$E"
if ! "$E/bin/python" src/gr1_runtime.py --imports-only; then
    echo '7f9accec8db6434f514c0160c38a7faeeed1d0563f0968950bf1d90ec2a90370  review/gr1_env.lock' | sha256sum -c -
    if [[ -s checks/gr1_runtime.json ]]; then
        echo 'Installed environment differs from the signed GR1 runtime.' >&2
        exit 1
    fi
    wheel="$XDG_CACHE_HOME/torch-2.7.1+cpu-cp310-cp310-manylinux_2_28_x86_64.whl"
    expected=1f04a373a3f643821f721da9898ef77dce73b5b6bfc64486f0976f7fb5f90e83
    if [[ ! -s "$wheel" ]]; then
        curl --noproxy mirrors.aliyun.com -fLsS --retry 4 -C - -o "$wheel.part" \
          https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.7.1%2Bcpu-cp310-cp310-manylinux_2_28_x86_64.whl
        echo "$expected  $wheel.part" | sha256sum -c -
        mv "$wheel.part" "$wheel"
    fi
    echo "$expected  $wheel" | sha256sum -c -
    "$E/bin/python" -m pip install pip==26.3.1 setuptools==80.10.2 wheel==0.48.0
    grep -Ev '^(torch|robosuite|robocasa)==' review/gr1_env.lock > "$TMPDIR/wheels.txt"
    "$E/bin/python" -m pip install --no-deps -r "$TMPDIR/wheels.txt" "$wheel"
    "$E/bin/python" -m pip install --no-deps -e "$OUT/vendor/gr1/robosuite" -e "$OUT/vendor/gr1/robocasa-gr1-tabletop-tasks"
    "$E/bin/python" src/gr1_runtime.py --imports-only
fi
"$E/bin/python" -u src/gr1_assets.py
"$E/bin/python" src/gr1_runtime.py
