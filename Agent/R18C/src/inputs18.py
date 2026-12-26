"""R18C paired B1 benchmark. Raw files are committed by complete round, never by case."""
import argparse,copy,csv,fcntl,hashlib,io,os,time,traceback,types
from collections import Counter
import numpy as np
from evalproto import D,region,make,PATHS,LOGICAL,canonical,raw_sha,atomic,digest,read,now,occupancy,MAP,require,BASE14

CASES=('F150','P90-B','BS5-90','F60','P42','BS2-42','R17','R18C')
DYNAMIC=CASES[-2:]
CALLS=dict(F150=150,F60=60)
R17=D.parent/'R17'
INPUT_PLAN=D/'plans/b1.json'
MODEL_SHA='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
DEPLOY_SHA='a9c8df79dd8c4d0f9296de41c3217e32b20e9529daf7585f9e82ae3487318281'
assert D.name=='R18C' and __debug__
clock=time.perf_counter_ns


def order(j):
    offset=(j//2)%8 if j<112 else j-112-j%2
    cases=CASES[offset:]+CASES[:offset]
    return list(reversed(cases)) if j%2 else list(cases)


def locked_inputs(write=False):
    """Validate all 120 R14C observations using their original archive, then bind our balanced order."""
    import benchio
    manifest,examples=benchio.dataset()
    entries=[]
    for j,v in enumerate(manifest['b1']):
        assert v['round']==j
        entry={k:v[k] for k in ('wave','slot','suite','task_id','episode','input_sha256','first_frame','task')}
        entries.append(dict(round=j,order=order(j),**entry))
    assert len(entries)==120 and Counter(x['episode'] for x in entries)=={0:40,17:40,34:40}
    assert len(set((x['wave'],x['slot']) for x in entries))==120
    assert all(entries[j]['order']==entries[j-1]['order'][::-1] for j in range(1,120,2))
    assert all(Counter(x['order'][i] for x in entries)==dict.fromkeys(CASES,15) for i in range(8))
    assert digest(R17/'plans/deployment.json')==DEPLOY_SHA and digest(R17/'weights/router.pt')==MODEL_SHA
    old=read(D.parent/'R18B/plans/b1.json')['spec']['inputs']
    assert [{k:v for k,v in r.items() if k!='order'} for r in entries]==[{k:v for k,v in r.items() if k!='order'} for r in old]
    spec=dict(inputs=entries,model=manifest['model_sha256'],noise=manifest['noise_sha256'],
              r17_deployment=DEPLOY_SHA,r17_router=MODEL_SHA,cases=list(CASES),warmup=20,rounds=120,
              phases=['plain','replay'],bootstrap=20000,seed=42,manifest_sha256=canonical(manifest),
              source='../R14C/checks/bench/observations.json',observations=digest(BASE14/'checks/bench/observations.json'))
    lock=dict(spec=spec,signature=canonical(spec))
    if write:atomic(INPUT_PLAN,lock)
    assert read(INPUT_PLAN)==lock
    return manifest,examples


if __name__=='__main__':locked_inputs(True)
