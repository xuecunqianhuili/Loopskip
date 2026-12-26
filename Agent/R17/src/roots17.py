"""Lock native LIBERO train/dev roots, excluding official and engineering states."""
import argparse, collections, json, os
from concurrent.futures import ProcessPoolExecutor
from env17 import Sim,IllegalReset
from rootutil17 import (BASE,OFFICIAL,SUITES,SCALE,BUDGET,MAX_STEPS,NOOP,SETTLING_STEPS,
                        read,save,locked,key,sig,filed,quarantine,fingerprint)
SMOKE=BASE/'checks/smoke_roots.jsonl'
ROOTS=BASE/'plans/roots.jsonl'
CHECKS=BASE/'checks/disjoint.json'
CKPT=BASE/'checkpoints/roots'
DEPS=['rootutil17.py','env17.py','roots17.py']
TASKS=[(s,i) for s in SUITES for i in range(10)]
SMOKES=[(s,0) for s in SUITES]

def official():
    obj=read(OFFICIAL)
    assert obj.pop('signature')==sig(obj)
    assert obj['status']=='PASS' and obj['count']==2000 and obj['precision']==1/SCALE
    assert all(filed(BASE/'src'/p)==h for p,h in obj['code'].items())
    tasks={(r['suite'],r['task_id']):r for r in obj['tasks']}
    assert set(tasks)==set(TASKS) and all(len(r['hashes'])==50 for r in tasks.values())
    return tasks

def protocol():
    import importlib.util
    environment={m:filed(importlib.util.find_spec(m).origin) for m in
                 ['adapter.eval_libero','adapter.rendering']}
    project=BASE.parents[1]
    source=project/'simulator/LIBERO/libero/libero/envs'
    environment.update({str(p.relative_to(project)):filed(p) for p in sorted(source.rglob("*.py"))})
    return dict(official_fingerprints_sha256=filed(OFFICIAL),source=environment,
                code={f:filed(BASE/'src'/f) for f in DEPS},quota_per_task=BUDGET,
                suites=list(SUITES),control_limits=MAX_STEPS,settling=SETTLING_STEPS,noop=NOOP,
                init='BDDL native _reset_internal via ControlEnv.env.reset, hard_reset=False, no set_init_state',
                constructor='first 32 bits of SHA256 of compact JSON ["R17-native-construction",suite,task_id]',
                stream='seed NumPy and Python from first 32 bits of root_key immediately before native reset',
                root_key='sha256(compact JSON [17042,split,suite,task_id,root_index,attempt])',
                replay='reconstruct task, restore mutable model arrays and gripper, reseed, reset, settle, replay command prefix',
                order='suite, task_id, train then dev, root_index. slot = root_index % 4',
                comparison='cross-check raw/stabilized full FP64 hashes and canonical nonrobot qpos against both phases within task',
                placement_precision=1/SCALE,quaternion='normalized, largest absolute component positive',
                layout='all nonrobot free-joint xyz/quaternion and articulated joint qpos. Excludes time, velocities, robot and gripper. Fixture transforms absent from official qpos cannot waive a duplicate. Mutable model body transforms additionally hashed on every native replay.',
                official_access='only fingerprints and schema, separate official17 process')

def index(task):
    seen={}
    for i,row in enumerate(task['hashes']):
        for phase,d in row.items():
            for k,v in d.items():seen[v]=('official',i,phase,k)
    return seen

def collision(row,seen):
    for k in ('raw_sha256','stable_sha256','raw_layout','stable_layout'):
        if row[k] in seen:return dict(field=k,prior=list(seen[row[k]]))

def accept(row,seen):
    assert not collision(row,seen)
    for k in ('raw_sha256','stable_sha256','raw_layout','stable_layout'):
        seen[row[k]]=(row['split'],row['root_index'],k)

def path(s,t,split,i):
    return CKPT/split/f"{s}_{t:02}_{i:02}.json"

def check_record(data,task,split,i,signature):
    assert data['sha256']==sig({k:v for k,v in data.items() if k!='sha256'})
    r=data['root']
    assert r['signature']==signature
    assert r['attempt']==len(data['rejections'])
    for j,c in enumerate([*data['rejections'],r]):
        base=key(split,task['suite'],task['task_id'],i,j)
        assert all(c[k]==v for k,v in base.items())
    assert r['bddl_sha256']==task['bddl_sha256'] and r['schema_sha256']==sig(task['schema'])
    for prefix in ('raw','stable'):
        for k,v in fingerprint(data[prefix],task['schema']).items():
            assert r[prefix+'_'+k]==v
    return r

def make_one(sim,task,split,i,seen,signature):
    from robosuite.utils.errors import RandomizationError
    s,t=task['suite'],task['task_id']
    p=path(s,t,split,i)
    if p.exists():
        try:
            r=check_record(read(p),task,split,i,signature)
            assert not collision(r,seen)
            return r
        except (KeyError,AssertionError,ValueError,TypeError,IndexError):
            quarantine(p,'invalid')
    rejected=[]
    for attempt in range(128):
        r=key(split,s,t,i,attempt)
        try:
            r.update(sim._init(r))
        except (IllegalReset,RandomizationError) as exc:
            rejected.append(dict(r,reason=type(exc).__name__,detail=str(exc)))
            continue
        hit=collision(r,seen)
        if hit:
            rejected.append(dict(r,reason='duplicate',detail=hit))
            continue
        r.update(signature=signature,checkpoint=str(p.relative_to(BASE)))
        d=dict(root=r,raw=sim.raw.tolist(),stable=sim.stable.tolist(),rejections=rejected)
        d['sha256']=sig(d)
        check_record(d,task,split,i,signature)
        save(p,d)
        return r
    save(BASE/'checks'/f'reset_failed_{s}_{t}_{split}_{i}.json',rejected)
    raise RuntimeError(("native reset exhausted",s,t,split,i,rejected[-1]))

def run_task(args):
    task,splits,signature=args
    sim=Sim(render=False);s,t=task['suite'],task['task_id']
    seen=index(task);rows=[]
    try:
        for split in splits:
            for i in range(BUDGET[split]):
                r=make_one(sim,task,split,i,seen,signature)
                accept(r,seen);rows.append(r)
                if (i+1)%4==0:print("committed",s,t,split,i+1,r['stable_sha256'],flush=True)
    finally:sim.close()
    return rows

def build(smoke,workers):
    tasks=official()
    spec=protocol()
    splits=['smoke'] if smoke else ['train','dev']
    selected=SMOKES if smoke else TASKS
    with ProcessPoolExecutor(max_workers=min(workers,len(selected))) as pool:
        rows=[r for group in pool.map(run_task,[(tasks[pair],splits,sig(spec)) for pair in selected]) for r in group]
    assert len(rows)==len({r['root_key'] for r in rows})==(16 if smoke else 2560)
    assert all(r['slot']==i%4 for i,r in enumerate(rows))
    for split in splits:
        assert sum(r['split']==split for r in rows)==len(selected)*BUDGET[split]
    if not smoke:save(BASE/'plans/root_protocol.json',spec)
    p=SMOKE if smoke else ROOTS
    save(p,rows,lines=True)
    print("frozen",p,len(rows),filed(p),flush=True)

def verify(write=True):
    tasks=official()
    spec=read(BASE/'plans/root_protocol.json')
    assert protocol()==spec
    signature=sig(spec)
    seen={pair:index(t) for pair,t in tasks.items()}
    totals=collections.Counter();rejections=collections.Counter();audit=[]
    keys=set();split_rows=collections.defaultdict(list)
    for p,splits,rowkeys in [(ROOTS,('train','dev'),TASKS),(SMOKE,('smoke',),SMOKES)]:
        rows=[json.loads(x) for x in p.read_bytes().splitlines()]
        it=iter(rows)
        for s,t in rowkeys:
            for split in splits:
                for i in range(BUDGET[split]):
                    ck=path(s,t,split,i)
                    data=read(ck)
                    r=check_record(data,tasks[s,t],split,i,signature)
                    assert r==next(it) and r['checkpoint']==str(ck.relative_to(BASE))
                    assert r['root_key'] not in keys and not collision(r,seen[s,t])
                    accept(r,seen[s,t]);keys.add(r['root_key'])
                    split_rows[split].append(r)
                    totals[split]+=1
                    for q in data['rejections']:rejections[q['reason']]+=1
                    audit.append([r['root_key'],filed(ck)])
        assert next(it,None) is None
    assert totals==dict(train=1920,dev=640,smoke=16)
    out=dict(status='PASS',count=2560,counts=dict(totals),official=2000,
             protocol=signature,roots_sha256=filed(ROOTS),smoke_sha256=filed(SMOKE),
             checkpoints_sha256=sig(audit),official_fingerprints_sha256=filed(OFFICIAL),
             split_signatures={k:sig(v) for k,v in split_rows.items()},
             rejections=dict(rejections),duplicate_rejections=rejections['duplicate'],
             collisions=0,task_count=len(tasks),schema_by_task={f"{s}/{t}":v['schema'] for (s,t),v in tasks.items()},
             fields={k:spec[k] for k in ('comparison','quaternion','placement_precision','layout','official_access')})
    out['signature']=sig(out)
    if write:save(CHECKS,out)
    else:assert read(CHECKS)==out
    print("disjoint",out["counts"],out["rejections"],out["signature"],flush=True)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['smoke','build','verify','audit'])
    p.add_argument('--workers',type=int,default=4)
    arg=p.parse_args()
    assert os.environ.get('PYTHONHASHSEED')=='42' and not os.environ.get('CUDA_VISIBLE_DEVICES')
    if arg.command=='audit':verify(False)
    else:
        with locked(arg.command):
            if arg.command=='verify':verify()
            else:build(arg.command=='smoke',arg.workers)
