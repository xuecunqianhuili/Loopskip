"""Reuse R17 native replay and commits. The only extension to rollout is its table of slots."""
import os,sys,signal,time,traceback
from pathlib import Path
from multiprocessing.connection import Connection
import collect17 as c
from evalproto import D,canonical,read,atomic,require,digest,rendering,occupancy
from paths21 import LOGICAL21

OLD=D.parent/'R17'
BASE=D/'collection'
c.LOGICAL=LOGICAL21
def signature():
    files=['plans/protocol.json','plans/quality.json','checks/old.json','src/collect21.py','src/check21.py',
           'src/paths21.py','src/dynamic21.py','src/evalproto.py','env.sh']
    files+=['../'+a for a in ['R17/src/collect17.py','R17/src/env17.py','R17/src/rootutil17.py',
        'R16/src/model16.py','R16/src/dynamic16.py','R15/src/labels_features.py','R14C/src/paths14b.py',
        'R10F/src/inference.py','R17/src/dynamic17.py','R17/plans/roots.jsonl','R17/plans/anchors.jsonl']]
    assert read('checks/old.json')['status']=='PASS'
    spec={f:digest(f) for f in files}
    return dict(spec=spec,signature=canonical(spec))

def quality():
    q=read('plans/quality.json')
    return [a['wave'] for a in q['smoke']],q['suffix']

def tasks(w,stage):
    if stage=='smoke':return [(w,j,k) for j in range(3) for k in ('null','u')]
    assert stage=='production'
    extra=sorted({a['j'] for a in quality()[1] if a['wave']==w})
    return [(w,j,'null') for j in extra]+[(w,j,k) for j in range(3) for k in ('fast','slow')]

def where(stage,w,j,k):
    return BASE/'smoke' if stage=='smoke' else BASE/'suffix' if k=='null' else BASE

def validated(stage,unit,sig,repair=False):
    w,j,k=unit
    f=c.pathof(where(stage,*unit),*unit)
    if not f.exists():return
    d=(c.checked if repair else c.load)(f,sig,*unit)
    if not d:return
    assert len(d['rows'])==(sum((a['wave'],a['j'])==(w,j) for a in quality()[1]) if k=='null' and stage!='smoke' else 4)
    return d

def compare(row,old):
    c.equal(row,old,['root_key','slot','steps','success','terminal','end_state'],row['root_key'])
    n=row['start']-old['start']
    assert c.raw_sha(row['commands'])==c.raw_sha(old['commands'][n:])
    for t,u in zip(row['plans'],old['plans'][n//8:],strict=True):
        c.equal(t,u,[k for k in t if k not in ('ms','batch_slots','physical_calls','active')],(row['root_key'],t['step']))

def check_smoke(sig):
    evidence=[]
    for w in quality()[0]:
        for unit in tasks(w,'smoke'):
            _,j,k=unit
            d=validated('smoke',unit,sig)
            old=read(c.pathof(OLD/'collection',w,j,k if k=='u' else 'mother'))['rows']
            for row in d['rows']:compare(row,old[row['slot']])
            evidence.append([w,j,k,d['sha256']])
    assert len(evidence)==24
    atomic(D/'checks/empty_intervention.json',dict(status='PASS',nulls=48,proposals=48,
        errors=0,signature=sig,proof=evidence,gripper=read('plans/quality.json')['smoke']))

def execute(p,pipes,g,sig,stage,w,roots,anchors,conn):
    rs=roots[4*w:4*w+4]
    mom=read(c.pathof(OLD/'collection',w,-1,'mother'))
    assert mom['sha256']==canonical(mom['rows'])
    assert mom['signature']==read('checks/old.json')['collection_signature']
    mom=mom['rows']
    for unit in tasks(w,stage):
        _,j,k=unit
        jobs={}
        for a in anchors[w*12:w*12+12]:
            if a['j']!=j:continue
            i=a['slot']
            assert a['wave']==w and a['root_key']==rs[i]['root_key']==mom[i]['root_key']
            assert a['proposal']==mom[i]['plans'][a['step']//8]['proposal']
            if k=='null' and stage=='production' and not any(z['root_key']==a['root_key'] and z['j']==j for z in quality()[1]):continue
            idx=0 if k=='null' else a['proposal']+dict(fast=20,slow=40,u=0)[k]
            jobs[i]=dict(a,id=idx,kind=k)
        d=c.run(p,pipes,g,where(stage,*unit),sig,w,rs,j,k,jobs,mom)
        if k in ('null','u'):
            old=mom if k=='null' else read(c.pathof(OLD/'collection',w,j,k))['rows']
            for row in d['rows']:compare(row,old[row['slot']])
        conn.send(('part',unit))
    conn.send(w)
def worker(parent,fd):
    signal.signal(signal.SIGTERM,c.controlled_exit);c.follow_parent(int(parent))
    g=int(os.environ['R08_GPU'])
    conn=Connection(int(fd))
    if occupancy(g).get('available_mib',0)<10000:raise SystemExit(75)
    require(g);rendering()
    from dynamic21 import Dynamic,certify
    import torch
    cfg=signature();assert cfg==read('plans/collection.json')
    p=Dynamic();certify(p,'collection',g);p.slots={i:i for i in range(4)}
    roots=c.lines(OLD/'plans/roots.jsonl');anchors=c.lines(OLD/'plans/anchors.jsonl')
    with c.clients() as pipes:
        conn.send(-2)
        while True:
            job=conn.recv()
            if job==-1:break
            stage,w=job
            if stage=='production':
                assert read('checks/empty_intervention.json')['signature']==cfg['signature']
            execute(p,pipes,g,cfg['signature'],stage,w,roots,anchors,conn)
            print('peak reserved MiB',torch.cuda.max_memory_reserved()/2**20,flush=True)
    conn.close()

if __name__=='__main__':
    try:worker(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();raise
