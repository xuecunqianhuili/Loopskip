"""R21C layout-excluded independent resets. CPU only, one task per worker.
Uses the R17 native simulator and independent placement verifier verbatim.
"""
import argparse, fcntl, json, os
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from functools import lru_cache
from evalproto import D,P,SUITES,MAX_STEPS,read,atomic,digest,canonical
from rootutil17 import ctor,sig,fingerprint
from recheck_roots17 import placement

TASKS=[(s,t) for s in SUITES for t in range(10)]
FIELDS=('raw_sha256','stable_sha256','raw_layout','stable_layout')
CACHE=D/'shards/roots'
SEED=213042
COUNTS={'engineering':4,'native_engineering':4,'train':32,'price':4,'confirm':4}

def root_key(split,suite,tid,index,attempt):
    assert split in COUNTS
    k=sig([SEED,split,suite,tid,index,attempt])
    return dict(root_key=k,split=split,suite=suite,task_id=tid,root_index=index,attempt=attempt,
                seed=int(k[:8],16),constructor_seed=ctor(suite,tid),slot=index%4,limit=MAX_STEPS[suite])

@lru_cache(None)
def baseline():
    src=['src/simrootsc.py','../R17/src/rootutil17.py','../R17/src/env17.py','../R17/src/recheck_roots17.py',
         '../R17/checks/official_fingerprints.json','../R17/checks/smoke_roots.jsonl','../R17/checks/disjoint.json',
         '../R17/plans/roots.jsonl','../R21B/plans/independent.json']
    spec=dict(seed=SEED,roots_per_task=COUNTS,engineering_tasks=[list(TASKS[0])],source={k:digest(D/k) for k in src},
        root_key='SHA256 of compact JSON [213042,split,suite,task_id,root_index,attempt] excluding duplicate seeds and task-local raw/stable states + canonical nonrobot poses',
        slots='root_index%4',order='train wave = 40 * (index//4) + task; other waves by task',
        reset='R17 native constructor, placement rejection and controller reset, 30 settling steps, 1e-6 quaternion-normalized layout')
    old=D.parent/'R17'
    hist=read(old/'checks/disjoint.json')
    assert hist['roots_sha256']==digest(old/'plans/roots.jsonl')
    assert hist['official_fingerprints_sha256']==digest(old/'checks/official_fingerprints.json')
    assert hist['smoke_sha256']==digest(old/'checks/smoke_roots.jsonl')
    official=read(old/'checks/official_fingerprints.json')
    assert official['signature']==sig({k:v for k,v in official.items() if k!='signature'})
    lookup={(r['suite'],r['task_id']):r for r in official['tasks']}
    assert len(lookup)==40 and set(lookup)==set(TASKS)
    used={};keys=set();seeds={42}
    for t,ref in lookup.items():
        assert len(ref['hashes'])==50
        used[t]={v for r in ref['hashes'] for phase in r.values() for v in phase.values()}
    prior=read(D.parent/'R21B/plans/independent.json')
    assert prior['signature']==canonical({k:v for k,v in prior.items() if k!='signature'})
    rows=[json.loads(x) for path in ('plans/roots.jsonl','checks/smoke_roots.jsonl') for x in (old/path).read_bytes().splitlines()]
    rows.extend(q['native_root'] for w in prior['waves'] for q in w['slots'])
    for r in rows:
        t=r['suite'],r['task_id']
        assert r['root_key'] not in keys and all(r[k] not in used[t] for k in FIELDS)
        keys.add(r['root_key']);seeds.add(r['seed']);used[t].update(r[k] for k in FIELDS)
    assert len(keys)==3216
    return spec,lookup,used,keys,seeds

def overlap(r,used,keys,seeds):
    if r['root_key'] in keys:return 'root_key'
    if r['seed'] in seeds:return 'seed'
    return next((k for k in FIELDS if r[k] in used),None)

def create(sim,split,task,i,used,keys,seeds,source):
    from env17 import IllegalReset
    from robosuite.utils.errors import RandomizationError
    failures=[]
    for a in range(128):
        r=root_key(split,*task,i,a)
        try:
            with patch('env17.key',root_key):
                r.update(sim._init(r))
        except (IllegalReset,RandomizationError) as exc:
            failures.append(dict(r,reason=type(exc).__name__,detail=str(exc)))
            continue
        k=overlap(r,used,keys,seeds)
        if k:
            failures.append(dict(r,reason='duplicate',detail=k));continue
        r.update(signature=source)
        record=dict(root=r,rejections=failures,raw=sim.raw.tolist(),stable=sim.stable.tolist())
        record['sha256']=canonical(record)
        return record
    raise RuntimeError(('No legal native reset after 128 attempts',task,i,failures[-1]))

def validate(data,split,task,i,ref,used,keys,seeds,source):
    assert data['sha256']==canonical({k:v for k,v in data.items() if k!='sha256'})
    r=data['root']
    assert r['signature']==source and len(data['rejections'])==r['attempt']
    for a,v in enumerate(data['rejections']+[r]):
        assert all(v[k]==q for k,q in root_key(split,*task,i,a).items())
        if v is not r:
            assert v['reason'] in ('IllegalReset','RandomizationError','duplicate')
            if v['reason']=='duplicate':assert overlap(v,used,keys,seeds)==v['detail']
    assert r['schema_sha256']==sig(ref['schema']) and r['bddl_sha256']==ref['bddl_sha256']
    assert abs(data['stable'][0]-data['raw'][0]-1.5)<1.e-10
    for field in ('raw','stable'):
        state,layout=placement(data[field],ref['schema'])
        assert (r[field+'_sha256'],r[field+'_layout'])==(state,layout)
        assert fingerprint(data[field],ref['schema'])==dict(sha256=state,layout=layout)
    assert overlap(r,used,keys,seeds) is None
    used.update(r[k] for k in FIELDS);keys.add(r['root_key']);seeds.add(r['seed'])
    return r

def emit(path,d,readonly):
    if readonly:assert read(path)==d
    else:atomic(path,d)

def freeze(split,records,source,readonly):
    native=split=='native_engineering'
    out=D/'native_e' if native else D
    name='engineering' if native else split
    files={k:h for _,k,h in records}
    rows=[d['root'] for d,_,_ in records]
    failures=[v for d,_,_ in records for v in d['rejections']]
    rows.sort(key=lambda r:(r['root_index']//4,TASKS.index((r['suite'],r['task_id'])),r['slot']))
    assert len(rows)==COUNTS[split]*(1 if name=='engineering' else 40)
    waves=[]
    for w in range(len(rows)//4):
        top=P['topology'][w%8]
        slots=[dict(suite=r['suite'],task_id=r['task_id'],episode=r['root_index'],slot=r['slot'],
                    split=split,root_key=r['root_key'],root_index=r['root_index'],
                    initial_seed=r['seed'],native_root=r) for r in rows[4*w:4*w+4]]
        assert [q['slot'] for q in slots]==[0,1,2,3]
        waves.append(dict(wave=w,slots=slots,worker=top['worker'],gpu=top['gpu']))
    payload=dict(roots=len(rows),waves=waves,seed=SEED,source_signature=source,split=split,files=files,
                 checked_against=dict(official=2000,R17=2576,R21B=640),rejections=failures)
    payload['signature']=canonical(payload)
    emit(out/f'plans/{name}.json',payload,readonly)
    print('verified',split,len(rows),'wave count',len(waves),'rejections',len(failures),flush=True)

def task_job(task,readonly):
    spec,lookup,used,keys,seeds=baseline()
    source=canonical(spec)
    used=set(used[task]);keys=set(keys);seeds=set(seeds)
    sim=None;allrows={}
    try:
        for split,count in COUNTS.items():
            if 'engineering' in split and task!=TASKS[0]:continue
            records=[]
            for i in range(count):
                path=CACHE/split/f'{task[0]}_{task[1]:02d}_{i:02d}.json'
                if not path.is_file():
                    assert not readonly
                    if sim is None:
                        from env17 import Sim
                        sim=Sim(render=False)
                    atomic(path,create(sim,split,task,i,used,keys,seeds,source))
                data=read(path)
                validate(data,split,task,i,lookup[task],used,keys,seeds,source)
                records.append((data,str(path.relative_to(D)),digest(path)))
            if 'engineering' in split:freeze(split,records,source,readonly)
            allrows[split]=records
        print('verified independent reset',task,flush=True)
    finally:
        if sim is not None:sim.close()
    return allrows

def generate(n,readonly):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
    spec,_,_,keys,seeds=baseline()
    source=canonical(spec)
    emit(D/'plans/reset.json',dict(spec=spec,signature=source),readonly)
    with ProcessPoolExecutor(max_workers=n) as pool:
        records=list(pool.map(task_job,TASKS,[readonly]*len(TASKS)))
    rows=[d['root'] for rec in records for data in rec.values() for d,_,_ in data]
    assert len({r['root_key'] for r in rows}-keys)==len({r['seed'] for r in rows}-seeds)==len(rows)==1608
    for split in ('train','price','confirm'):
        freeze(split,[x for t in records for x in t[split]],source,readonly)
    emit(D/'checks/reset.json',dict(status='PASS',signature=source,verified=len(rows),collisions=0,
        splits={s:sum(r['split']==s for r in rows) for s in COUNTS}),readonly)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--readonly',action='store_true')
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    if args.readonly:generate(args.workers,True)
    else:
        with (D/'run/roots.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            generate(args.workers,False)
