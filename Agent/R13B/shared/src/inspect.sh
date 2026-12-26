#!/usr/bin/env bash
set -euo pipefail
source /home/jmguo/code/LooSkip/Agent/R13B/shared/env.sh "$1"
export CUDA_VISIBLE_DEVICES=""
echo $$ >run/inspect.pid
date -Is
if [[ $BENCH == shared ]];then
(cd "$REPO/checkpoints/Wan2.1-T2V-1.3B" && sha256sum -c "$A/review/wan.sha256")
(cd "$A"; "$PY" - <<'PY'
import json,hashlib,pathlib
for name,h in json.load(open('review/delivery.json'))['data'].items():
 if hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest()!=h:raise ValueError(name)
print('1073 R13A checks verified')
PY
)
else
prefix=robotwin50; [[ $BENCH != robocasa_gr1 ]] || prefix=$BENCH
grep "  $prefix/LoopedWAM-E/" "$A/review/expected.sha256" | sort >checks/expected.sha256.$$
mv checks/expected.sha256.$$ checks/expected.sha256
test "$(wc -l < checks/expected.sha256)" == 2
grep "  $prefix/LoopedWAM-E/" "$A/weights/SHA256SUMS" |sort |cmp - checks/expected.sha256
(cd "$A"/weights; sha256sum -c "$D/checks/expected.sha256")
[[ $(git -C "$OFF" rev-parse HEAD) == 51aac2536c4857275a66f0229ad02a1351a5c341 ]]
test -z "$(git -C "$OFF" status --porcelain)"
"$PY" - <<'PY'
import torch,os,json,pathlib
from loopedwam.models.elastic import load_elastic
from loopedwam.data.normalizer import load_normalizers,MODES
b=os.environ['BENCH'];d=14 if b=='robotwin' else 29
w=pathlib.Path(os.environ['A'])/'weights'/('robotwin50' if d==14 else b)/'LoopedWAM-E'
net,p=load_elastic(w/'policy.pt',pathlib.Path(os.environ['REPO'])/'checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth',device='cpu')
assert net.parent.action_dim==net.parent.proprio_dim==d and len(net.student.virtual_schedule())==30
norm=load_normalizers(w/'dataset_stats.json',MODES[b])
assert all(q.scale.numel()==d and torch.isfinite(q.scale+q.offset).all() for q in norm.values())
print(w, p['format_version'],list(p.keys()),MODES[b],net.student.virtual_schedule())
PY
fi
date -Is; echo OK >checks/inspect.ok.tmp; mv checks/inspect.ok.tmp checks/inspect.ok
