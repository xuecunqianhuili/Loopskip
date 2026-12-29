"""Reserve and verify independent native placements for optional confirmation.

Single-process CPU reset only. Never choose roots using episode or model outputs.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from evalproto import D,P,SUITES,atomic,read,digest,canonical
from simb import OLD,NOISE,independent_key
from rootutil17 import sig,fingerprint
from recheck_roots17 import placement

TASKS=[(suite,tid) for suite in SUITES for tid in range(10)]
FIELDS=('raw_sha256','stable_sha256','raw_layout','stable_layout')
CACHE=D/'checkpoints/independent'

def baseline():
    src=['src/simb.py','src/independentb.py','plans/protocol.json','plans/dev.json','checks/dev_roots.json',
        '../R17/src/rootutil17.py','../R17/src/env17.py','../R17/src/recheck_roots17.py',
        '../R17/checks/official_fingerprints.json','../R17/checks/smoke_roots.jsonl',
        '../R17/checks/disjoint.json','../R17/plans/roots.jsonl']
    payload=dict(seed=21272,split='independent',roots_per_task=16,source={k:digest(D/k) for k in src},
        root_key='SHA256 of compact JSON [21272,"independent",suite,task_id,root_index,attempt]',
        schedule='suite, task_id, root_index increasing, slot=index%4, blocks of four per task',
        placement='native placement and controller reset, 30 settling steps, R17 overlap exclusion by task')
    protocol=read(D/'plans/protocol.json')
    assert canonical(protocol['spec'])==protocol['signature'] and '21272' in protocol['spec']['split']['additional']
    hist=read(OLD/'checks/disjoint.json')
    assert hist['roots_sha256']==digest(OLD/'plans/roots.jsonl')
    assert hist['official_fingerprints_sha256']==digest(OLD/'checks/official_fingerprints.json')
    assert hist['smoke_sha256']==digest(OLD/'checks/smoke_roots.jsonl')
    official=read(OLD/'checks/official_fingerprints.json')
    assert official['signature']==sig({k:v for k,v in official.items() if k!='signature'})
    lookup={(r['suite'],r['task_id']):r for r in official['tasks']}
    assert len(lookup)==40 and set(lookup)==set(TASKS)
    seen={}
    allkeys=set();seeds=set()
    for t,ref in lookup.items():
        assert len(ref['hashes'])==50
        seen[t]={v for row in ref['hashes'] for phase in row.values() for v in phase.values()}
    for path in ('plans/roots.jsonl','checks/smoke_roots.jsonl'):
        for line in (OLD/path).read_bytes().splitlines():
            r=json.loads(line)
            t=r['suite'],r['task_id']
            assert r['root_key'] not in allkeys and all(r[k] not in seen[t] for k in FIELDS)
            allkeys.add(r['root_key']);seeds.add(r['seed'])
            seen[t].update(r[k] for k in FIELDS)
    assert len(allkeys)==2576
    return payload,lookup,seen,allkeys,seeds

def overlap(r,used,keys,seeds):
    if r['root_key'] in keys:return 'root_key'
    if r['seed'] in seeds:return 'seed'
    return next((k for k in FIELDS if r[k] in used),None)

def create(sim,task,i,used,keys,seeds,source):
    from env17 import IllegalReset
    from robosuite.utils.errors import RandomizationError
    failures=[]
    for a in range(128):
        row=independent_key('independent',*task,i,a)
        try:
            with patch('env17.key',independent_key):
                row.update(sim._init(row))
        except (IllegalReset,RandomizationError) as exc:
            failures.append(dict(row,reason=type(exc).__name__,detail=str(exc)))
            continue
        k=overlap(row,used,keys,seeds)
        if k:
            failures.append(dict(row,reason='duplicate',detail=k))
            continue
        row.update(signature=source)
        record=dict(root=row,rejections=failures,raw=sim.raw.tolist(),stable=sim.stable.tolist())
        record['sha256']=canonical(record)
        return record
    raise RuntimeError(('No legal native reset after 128 attempts',task,i,failures[-1]))

def validate(data,task,i,reference,used,keys,seeds,source):
    assert data['sha256']==canonical({k:v for k,v in data.items() if k!='sha256'})
    r=data['root']
    assert r['signature']==source and len(data['rejections'])==r['attempt']
    for a,row in enumerate(data['rejections']+[r]):
        expected=independent_key('independent',*task,i,a)
        assert all(row[k]==v for k,v in expected.items())
        if row is not r:
            assert row['reason'] in ('IllegalReset','RandomizationError','duplicate')
            if row['reason']=='duplicate':assert overlap(row,used,keys,seeds)==row['detail']
    assert r['schema_sha256']==sig(reference['schema']) and r['bddl_sha256']==reference['bddl_sha256']
    assert abs(data['stable'][0]-data['raw'][0]-1.5)<1.e-10
    for field in ('raw','stable'):
        state,layout=placement(data[field],reference['schema'])
        assert (r[field+'_sha256'],r[field+'_layout'])==(state,layout)
        assert fingerprint(data[field],reference['schema'])==dict(sha256=state,layout=layout)
    assert overlap(r,used,keys,seeds) is None
    used.update(r[k] for k in FIELDS)
    keys.add(r['root_key']);seeds.add(r['seed'])
    return r

def yield_under_load():
    def sample():
        a=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
        return sum(a),a[3]
    while True:
        a,b=sample();time.sleep(.4);c,d=sample()
        free=(d-b)*len(os.sched_getaffinity(0))/max(1,c-a)
        try:
            status=read(D.parent/'R22/STATUS.json')
            shared=bool(status.get('active_lanes',0)) and abs(time.time()-status['ts'])<150
        except (OSError,ValueError,KeyError):
            shared=True
        if not shared or free>=.65:return
        print('CPU under load, deferring native resets',free,flush=True)
        time.sleep(15)

def output(path,d,readonly):
    if readonly:assert read(path)==d
    else:atomic(path,d)

def generate(readonly):
    src,lookup,seen,keys,seeds=baseline()
    source=canonical(src)
    output(D/'plans/independent_protocol.json',dict(spec=src,signature=source),readonly)
    sim=None
    rows=[];files={};failures=[]
    try:
        for t in TASKS:
            if not readonly:yield_under_load()
            s,tid=t
            for i in range(16):
                path=CACHE/f'{s}_{tid:02d}_{i:02d}.json'
                if not path.is_file():
                    assert not readonly
                    if sim is None:
                        from env17 import Sim
                        sim=Sim(render=False)
                    record=create(sim,t,i,seen[t],keys,seeds,source)
                    atomic(path,record)
                data=read(path)
                r=validate(data,t,i,lookup[t],seen[t],keys,seeds,source)
                files[str(path.relative_to(D))]=digest(path)
                rows.append(r)
                failures.extend(data['rejections'])
            print('Independent roots verified',len(rows),t,'rejections',len(failures),flush=True)
    finally:
        if sim is not None:sim.close()
    assert len(rows)==640 and len(keys)==2576+640 and len(files)==640
    assert len(list(CACHE.glob('*.json')))==640
    waves=[]
    for w in range(160):
        logical=P['topology'][w%8]
        slots=[dict(suite=r['suite'],task_id=r['task_id'],episode=r['root_index'],slot=r['slot'],
                    split='independent',root_key=r['root_key'],root_index=r['root_index'],
                    source_wave=w,initial_seed=r['seed'],native_root=r) for r in rows[4*w:4*w+4]]
        assert [q['slot'] for q in slots]==[0,1,2,3]
        waves.append(dict(wave=w,source_wave=w,slots=slots,worker=logical['worker'],gpu=logical['gpu']))
    plan=dict(roots=len(rows),waves=waves,noise_sha256=NOISE,seed=21272,source_signature=source,
        checked_against=dict(official=2000,train=1920,dev=640,smoke=16),files=files)
    plan['signature']=canonical(plan)
    target=D/'plans/independent.json'
    output(target,plan,readonly)
    proof=dict(status='PASS',plan_sha256=digest(target),verified=len(rows),collisions=0,rejections=failures,
               wave_count=len(waves),seed=21272,source_signature=source,checked_against=plan['checked_against'])
    output(D/'checks/independent_roots.json',proof,readonly)
    print('PASS independent placements',proof,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--readonly',action='store_true')
    args=ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
    if args.readonly:generate(True)
    else:
        if os.nice(0)<15:os.nice(15-os.nice(0))
        with (D/'run/independent.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            generate(False)
