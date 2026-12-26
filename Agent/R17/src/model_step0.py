"""R17 isolated same-batch model gate and re-admission for collection devices."""
import os,sys,traceback,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from evalproto import D,BASE14,MAP,atomic,canonical,digest,read,raw_sha,occupancy,require,LOGICAL,PHYS
from dynamic17 import Dynamic,R16,R16_PACKAGE,with_r16,SHA,WEIGHT
import dynamic17,model16
from dynamic15 import as_static
from step0c import INPUT,as_np,hext,inputs,stack,sha
from adapter.eval_libero import to_libero_actions

def portable(x):
    return json.loads(json.dumps(x,allow_nan=False))

def eq(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and as_np(a).tobytes()==as_np(b).tobytes()

def independent(r,x):
    """FP32 from original tensors. Stable sort on the entire nonempty score table."""
    def linear(a,l):return F.linear(a,l.weight,l.bias)
    z=(x-r.mean)/r.std
    raw=z
    for j in (0,2,4):
        raw=linear(raw,r.selector[j])
        if j<4:raw=F.silu(raw)
    c=raw[:,:6]-raw[:,:6].mean(1,keepdim=True)
    scores=raw[:,6:7]+c@r.X.T
    if raw.shape[1]>7:scores=scores+raw[:,7:]@r.P.T
    v,order=scores.sort(dim=1,descending=True,stable=True)
    u=order[:,0]+1
    top=v[:,0];gap=v[:,0]-v[:,1]
    scalars=(torch.stack((top,gap),1)-r.mu)/r.sd
    gi=torch.cat([z,r.X[u-1],scalars],1)
    h=F.silu(linear(gi,r.gate[0]))
    g=linear(h,r.gate[2]).flatten()
    decision=torch.where(g>0,u,0)
    return scores,u,top,gap,h,g,decision

def check_head(p):
    items=independent(p.router,p.features)
    for a,b in zip((p.scores,p.proposal,p.score,p.gap,p.h,p.gate,p.decision),items,strict=True):
        assert torch.isfinite(a).all()
        eq(a,b)
    eq(items[-1],p.router(p.features))
    info=[p.routing(i) for i in range(len(p.features))]
    for row in info:del row['h']
    return dict(scores=hext(p.scores),h=hext(p.h),decision=p.decision.tolist(),rows=info)

def fixtures(p,obs):
    yield 'B4',inputs(p,obs,4),None
    yield 'B4_pad',inputs(p,obs,2),[0,1]
    for i in range(4):
        yield 'B1_'+str(i),p.inputs(obs['images'][i:i+1],obs['states'][i:i+1],[obs['prompts'][i]]),None

def evidence(p,args):
    details=[]
    out=p.plan(args,details=details)
    assert torch.isfinite(out).all() and len(details)==2
    assert all(raw_sha(noise)==read(R16/'plans/deployment.json')['protocol']['noise_sha256'] for noise in as_np(args[-1]))
    names=tuple((a,t) for a,t in p.calls)
    assert names==tuple((s,PHYS[s]) for s in sum(p.batch_slots,[]))
    return dict(ids=p.ids,slots=p.batch_slots,calls=p.calls,inputs=[hext(v) for v in args],noise=hext(args[-1]),
           velocity=[hext(t[-2]) for t in details],updates=[hext(t[-1]) for t in details],
           normalized=hext(p.last_normalized),physical=hext(out),
           commands=sha(np.stack([to_libero_actions(a) for a in as_np(out)]).tobytes()))

def stack_gate(p,g):
    old=read(BASE14/'checks/actual_trace.json')['BS2-42']
    assert old['status']=='PASS' and old['fixture']==digest(INPUT) and old['model']==SHA==digest(WEIGHT)
    assert old['stack']==stack() and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==MAP[g]['visible']
    assert not any(v.requires_grad for v in list(p.net.parameters())+list(p.router.parameters()))
    return torch.load(INPUT,map_location='cpu',weights_only=True)

def sentinel(p,obs):
    assert p.collection and p.force is None and p.active is None and p.collect
    args=inputs(p,obs,4)
    a=evidence(p,args)
    head=check_head(p)
    assert a['ids']==head['decision']
    p.force=[0,1,6,15]
    try:b=evidence(p,args)
    finally:p.force=None
    assert head==check_head(p)
    return portable(dict(head=head,normal=a,forced=b,feature=hext(p.features)))

@torch.inference_mode()
def collection_certify(p,g):
    manifest=read(D/'checks/model_step0.json')
    assert manifest['status']=='PASS' and manifest['source']==source()
    obs=stack_gate(p,g)
    try:check=sentinel(p,obs)
    except AssertionError:
        traceback.print_exc()
        raise SystemExit(74)
    if check!=manifest['sentinel']:
        atomic(D/f'checks/collection_drift_{g}_{os.getpid()}.json',check)
        raise SystemExit(74)
    file=D/f'checks/collection_gpu{g}.json'
    atomic(file,dict(status='PASS',uuid=MAP[g]['visible'],sentinel=canonical(check),gate=digest(D/'checks/model_step0.json')))
    print('R16 frozen head collection replay PASS',g,file,flush=True)
    return file

def source():
    return {str(f):digest(f) for f in [Path(__file__).resolve(),Path(dynamic17.__file__),R16_PACKAGE,
           R16/'src/model16.py',R16/'src/dynamic16.py',R16/'plans/deployment.json',INPUT]}

@torch.inference_mode()
def main():
    g=int(os.environ['R08_GPU'])
    if occupancy(g).get('available_mib',0)<9000:raise SystemExit(75)
    require(g)
    p=Dynamic(R16_PACKAGE)
    obs=stack_gate(p,g)
    ref=with_r16(p)
    record=sentinel(p,obs)
    tested={}
    for name,args,active in fixtures(p,obs):
        p.active=ref.active=active
        actual=evidence(p,args)
        assert evidence(ref,args)==actual
        eq(p.features,ref.features)
        head=check_head(p)
        assert head['decision']==actual['ids']
        fixed={}
        if active is None:
            for k,tag in enumerate(('P42','BS2-42')):
                p.force=[k]*len(args[-1])
                a=evidence(p,args)
                assert head==check_head(p)
                p.collect=False
                assert evidence(p,args)==a
                p.collect=True;p.force=None
                original=as_static(ref,tag)
                original.ids=a['ids'];original.batch_slots=LOGICAL[k]
                assert evidence(original,args)==a,(name,k)
                fixed[tag]=a
        tested[name]=dict(actual=actual,head=head,static=fixed,feature=hext(ref.features))
        print('R16 same-batch replay PASS',name,flush=True)
    p.active=None
    neg=torch.full((4,20),-3.,device=p.device)
    neg[1,5]=-1
    u,top,gap=model16.propose(neg)
    assert u.tolist()==[1,6,1,1] and (top<0).all()
    assert model16.decide(u,torch.tensor([1.,1.,0.,-1.],device=p.device)).tolist()==[1,6,0,0]
    report=dict(status='PASS',source=source(),stack=stack(),sentinel=record,fixtures=tested,
                no_intervention_changes=True,negative_ties=True,zero_reject=True,noise_seed=42,model=SHA)
    atomic(D/'checks/model_step0.json',portable(report))
    collection_certify(p,g)
    print('model_step0 PASS',g,torch.cuda.max_memory_allocated()/2**20,flush=True)

if __name__=='__main__':
    try:main()
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc()
        raise SystemExit(75)
