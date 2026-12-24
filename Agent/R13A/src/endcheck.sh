#!/usr/bin/env bash
# Only the engineering delivery audit. No launches or authorization changes.
set -euo pipefail
source /home/jmguo/code/LooSkip/Agent/R13A/src/base.sh
export CUDA_VISIBLE_DEVICES=""
stamp=$(date -u +%Y%m%dT%H%M%SZ)
evidence="$OUT/logs/verify-$stamp"
mkdir "$evidence"
for b in gr1 twin; do
    rc=0
    ./reproduce_commands.sh verify "$b" >"$evidence/$b.log" 2>&1 || rc=$?
    echo "$b verify rc=$rc" | tee -a "$evidence/summary"
    grep '^signature ' "$evidence/$b.log" || true
    tail -n 1 "$evidence/$b.log" | cut -c 1-280
    if [[ "$b" == gr1 ]]; then
        [[ "$rc" == 1 ]]
        grep -q '^report13.Drift: raw render drift ' "$evidence/gr1.log"
    else
        [[ "$rc" == 0 ]]
        grep -q "'status': 'READY'" "$evidence/twin.log"
    fi
done
"$PY" src/unit.py >"$evidence/unit.log"
"$PY" src/test_report13.py >"$evidence/report_unit.log"
"$PY" src/twin_contract_test.py >"$evidence/prefix_unit.log"
"$OUT/env/review/bin/ruff" check --select E9,F63,F7,F82 src >"$evidence/ruff.log"
for f in reproduce_commands.sh src/*.sh; do bash -n "$f"; done
test -x reproduce_commands.sh
test -z "$(find results -type f -print -quit)"
PYTHONPATH=src "$PY" - <<'PY'
from ledger import *
from report13 import gate,Drift
from resources import devices
check(load(OUT/'plans/authorized.json')['args']['stage']=='selftest','not selftest authorization')
for bench,prefix in [('gr1','e88e27bf'),('twin','407959e3')]:
 root=next((OUT/'checks'/bench).glob(prefix+'*'))
 base=OUT/'plans'/bench/root.name
 m=load(base/'manifest.json')
 dev=devices()
 check(digest(dict(signature(bench),devices=dev))==root.name,'runtime mismatch')
 check(digest(layout(bench,dev))==digest(load(base/'layout.json')),'layout')
 check(len(load(base/'layout.json'))==TOTAL[bench],'layout size')
 check(len(list((base/'selftest').glob('*.json')))==2 and not (base/'full').exists(),'unexpected scene domains')
 for c in sample(bench):
  ref=load(root/'step0'/f'{c}.json')
  proof=ref['proof']
  check(proof['B']==1 and proof['seed']==42 and proof['H']==32 and proof['E']==(12 if bench=='gr1' else 24),'settings')
  for r in ROUTES:
   slots={'C':list(range(30)),'A':[0,1,2,*range(15,30)],'B':[0,1,2,*range(15,21),22,24,*range(26,30)],'S':list(range(30))}[r]
   pairs=[[k,k if k<3 else 3+(k-3)%6 if k<27 else k-18] for k in slots]*(5 if r=='S' else 2)
   check(proof['paths'][r]['evidence']['reads']==pairs,'reference physical binding')
   for i in (1,2):
    rec=load(rowfile(root,r,c,0,i))
    for q in rec['plans']:
     t=q['io']
     check(t['reads']==pairs and t['Kv']==4 and t['prefills']==1,'wrong slots')
     check(t['stats_sha256']==proof['stats_sha256']==EXPECTED[MODEL[bench]+'/LoopedWAM-E/dataset_stats.json'],'statistics')
     check(t['checkpoint_sha256']==proof['checkpoint_sha256']==EXPECTED[MODEL[bench]+'/LoopedWAM-E/policy.pt'],'checkpoint')
     check(q['executed']<=proof['E'],'command count')
 print(bench,'all 16 records, slots, model, stats, H/E, device, plan and stage verified')
PY
echo "verification logs $evidence"
