"""Audit the five completed cases independently, without consuming partial F_43 data."""
from common import *
from verify09 import CASES, NOISE, check_plan, check_case, verify_history, EXPECTED, ident
from datetime import datetime,timezone
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
cases=CASES[:5]
assert cases==('B0_42','C_42','F_42','B0_43','C_43')
pl=read(OUT/'plans/waves.json')
schedule=check_plan(pl)
for k,h in pl['protocol']['code'].items():assert digest(OUT/'src'/(k+'.py'))==h
static={k:pl[k] for k in ('protocol_sha256','topology_sha256')}
assert digest(BASE)==BASE_SHA and digest(STATS)==OFFICIAL_STATS_SHA
weights={'B0':BASE_SHA}
for m in ('C','F'):
    weights[m]=digest(OUT/'weights'/f'{m}_ep3_merged.pt')
    assert read(C/f'merge_{m}.json')['sha256']==weights[m]
anchors={}; checks={}; prev=0
for case in cases:
    m,sd=case.split('_')
    launches=[int(Path(p).parent.name) for p in read(OUT/f'results/{case}/run.json')['attempts']]
    assert min(launches)>prev and len(launches)==len(set(launches))
    prev=max(launches)
    spec={**static,'model_sha256':weights[m],'noise_sha256':NOISE[int(sd)]}
    rows,diags,lat=check_case(OUT,case,anchors,schedule,spec,None,True)
    assert set(rows)==EXPECTED==set(anchors)
    checks[case]=dict(episodes=len(rows),sha256=digest(OUT/f'results/{case}/episodes.jsonl'),success=sum(r[0] for r in rows.values()),
        latency=lat,keys=canonical(sorted((k,r) for k,r in rows.items())),movement={k:sum(d[k] for d in diags.values())/len(diags) for k in ('inside_mse','boundary_mse','switches')})
hist=verify_history(OUT,pl)
assert hist['changed_episodes']==0
save(root/'evidence.json',dict(status='VERIFIED_FIVE_CASES_ONLY',**static,checks=checks,keys=len(anchors),state_frame_mismatches=0,
    weights=weights,history=hist,verified_at=datetime.now(timezone.utc).isoformat(),episodes=10000,waves=2500,remaining=['F_43','B1','final six-case review'],
    verifier=digest(OUT/'src/verify09.py'),script=digest(Path(__file__))))
print('verified all five',flush=True)
