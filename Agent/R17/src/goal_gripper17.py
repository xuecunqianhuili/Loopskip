"""Supplemental engineering-only Goal pick-and-place replay, outside all scores."""
from pathlib import Path
import argparse, os, signal, fcntl
import numpy as np
import collect17 as c
from env17 import Sim
from rootutil17 import key,locked,read,save,sig,filed,BASE
from roots17 import official,index,accept,make_one,check_record,path as checkpoint

S,T,SPLIT='libero_goal',8,'smoke_gripper'
W=1708  # reserved engineering namespace outside mother/branch and formal wave ordinals
OUT=BASE/'checks/goal_gripper.json'
INPUTS=('checks/disjoint.json','checks/native_reset.json','checks/smoke_roots.jsonl',
        'plans/roots.jsonl','checks/official_fingerprints.json','checks/model_step0.json',
        'src/goal_gripper17.py','src/env17.py','src/rootutil17.py','src/roots17.py',
        'src/collect17.py','src/dynamic17.py','src/model_step0.py','src/eval17.py')

def spec():
    return {k:filed(BASE/k) for k in INPUTS}

def root_plan(create=False):
    task=official()[S,T]
    seen=index(task)
    for p in ('plans/roots.jsonl','checks/smoke_roots.jsonl'):
        for row in c.lines(p):
            if (row['suite'],row['task_id'])==(S,T):accept(row,seen)
    signature=sig(spec())
    base=Path('review/goal_gripper')/signature
    plan=base/'roots.jsonl'
    sim=Sim(False) if create else None
    rows=[]
    try:
        for i in range(4):
            if create:make_one(sim,task,SPLIT,i,seen,signature)
            data=read(checkpoint(S,T,SPLIT,i))
            row=check_record(data,task,SPLIT,i,signature)
            assert row['slot']==i and row['split']==SPLIT
            accept(row,seen);rows.append(row)
    finally:
        if sim is not None:sim.close()
    if create:save(BASE/plan,rows,lines=True)
    assert c.lines(plan)==rows
    return base,signature,rows

def targets(mom):
    jobs=[{} for _ in range(3)]
    switches=[]
    for i,r in enumerate(mom):
        n=len(r['plans'])
        assert n>=3 and r['start']==0 and r['slot']==i
        grip=np.asarray(r['commands'])[:,-1]
        changes=(np.flatnonzero(np.diff(grip)!=0)+1).tolist()
        for j in range(3):
            lo=j*n//3;hi=(j+1)*n//3
            z=min(range(lo,hi),key=lambda x:min(abs(8*x-b) for b in changes)) if changes else (lo+hi)//2
            if any(abs(8*z-b)<=4 for b in changes):
                switches.append(dict(slot=i,segment=j,step=8*z,changes=changes))
            jobs[j][i]=dict(kind='null',id=0,step=8*z)
    assert switches,'the supplemental Goal wave must actually include gripper transitions'
    return jobs,switches

def evidence():
    base,signature,roots=root_plan()
    digests={}
    def rows(j,kind):
        p=c.pathof(base,W,j,kind)
        d=c.load(p,signature,W,j,kind)
        digests[str(p)]=filed(p)
        assert len(d['rows'])==4
        for i,(r,root) in enumerate(zip(d['rows'],roots,strict=True)):
            assert r['slot']==i and r['root_key']==root['root_key']
            assert 0<=r['start']<r['steps']<=root['limit'] and r['start']%8==0
            assert len(r['commands'])==r['steps']-r['start']
            assert len(r['plans'])==(len(r['commands'])+7)//8
            for k,q in enumerate(r['plans']):
                assert q['step']==r['start']+k*8 and q['slot']==i
                assert q['remaining']==root['limit']-q['step']
                assert q['noise_sha256']==c.NOISE and q['id']==0 and q['steps_slots']==c.LOGICAL[0]
                assert q['action_sha256']==c.raw_sha(q['action'])
                assert r['commands'][8*k:8*(k+1)]==q['action'][:min(8,r['steps']-q['step'])]
        return d['rows']
    mom=rows(-1,'mother')
    jobs,changes=targets(mom)
    anchors=[];requests=0
    for j in range(3):
        for i,r in enumerate(rows(j,'null')):
            parent=mom[i]
            a=jobs[j][i]['step']
            assert r['start']==a and parent['commands'][a:]==r['commands']
            c.equal(r,parent,['steps','success','terminal','end_state'],(i,j,'terminal'))
            parent_plans=parent['plans'][a//8:]
            for b,p in zip(r['plans'],parent_plans,strict=True):
                c.equal(b,p,['step','slot','state','remaining','input_sha256','rgb_sha256','proprio_sha256',
                             'cameras','noise_sha256','id','steps_slots','action_sha256','action',
                             'raw_plan_sha256','normalized_sha256'],(i,j,b['step']))
                requests+=1
            anchors.append(dict(root_key=r['root_key'],slot=i,segment=j,step=a,end=r['steps']))
    result=dict(status='PASS',suite=S,task_id=T,namespace=SPLIT,wave=W,signature=signature,source=spec(),
                roots_sha256=filed(base/'roots.jsonl'),records=digests,anchors=anchors,gripper=changes,
                nulls=len(anchors),planning_boundaries=requests,max_abs_error=0,collisions=0)
    result['sha256']=sig(result)
    return result

def audit():
    result=evidence()
    assert read(OUT)==result
    return result

def gpu():
    g=int(os.environ['R08_GPU'])
    signal.signal(signal.SIGTERM,c.controlled_exit)
    c.follow_parent(os.getppid())
    with open(f'run/collect_gpu{g}.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if c.occupancy(g).get('available_mib',0)<10600:raise SystemExit(75)
        import torch
        c.require(g);c.rendering()
        base,signature,roots=root_plan(True)
        print('Goal supplemental engineering roots',signature,flush=True)
        from dynamic17 import Dynamic,R16_PACKAGE
        from model_step0 import collection_certify
        p=Dynamic(R16_PACKAGE)
        collection_certify(p,g)
        p.slots={i:i for i in range(4)}
        with c.clients() as pipes:
            def part(*args):return c.run(p,pipes,g,base,signature,W,roots,*args)
            mom=part()['rows']
            jobs,_=targets(mom)
            for j,task in enumerate(jobs):part(j,'null',task,mom)
        print('peak MiB',torch.cuda.max_memory_reserved()/2**20,flush=True)
    save(OUT,evidence())
    return audit()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--audit',action='store_true')
    mode.add_argument('--prepare',action='store_true')
    args=p.parse_args()
    if args.audit:out=audit()
    else:
        with locked("goal_gripper"):
            if args.prepare:
                assert not os.environ.get('CUDA_VISIBLE_DEVICES')
                print(root_plan(True)[1]);raise SystemExit(0)
            out=audit() if OUT.exists() else gpu()
    print(out['status'],out['nulls'],len(out['gripper']),out['sha256'],flush=True)
