"""Independent R15 and two-head equivalence checks. Only executed before serving."""
import argparse,fcntl,os,traceback
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
import dynamic15,dynamic16,labels
from evalproto import D,BASE14,digest,read,atomic,make,MAP,P,LOGICAL,PHYS,PATHS,region,occupancy,require
from dynamic16 import Dynamic,WEIGHT,SHA,R15,R15_PACKAGE,with_r15
from step0c import bitcheck as raw_bitcheck,as_np,hext,sha,INPUT,inputs,stack
from adapter.eval_libero import to_libero_actions


def bitcheck(x,y):
    # Singleton columns can be contiguous with a non-unit stride. Explicit
    # copies preserve bits and ensure unit stride even for B1.
    assert x.shape==y.shape and x.dtype==y.dtype
    def packed(t):
        return torch.empty(t.numel(),dtype=t.dtype,device=t.device).copy_(t.reshape(-1))
    raw_bitcheck(packed(x),packed(y))


def independent(pkg,x):
    """Direct computation from serialized tensors, no Router methods or cached outputs."""
    def network(name,z):
        weights=pkg[name]
        for j in range(0,len(weights),2):
            z=F.linear(z,weights[str(j)+'.weight'],weights[str(j)+'.bias'])
            if j+2<len(weights):z=F.silu(z)
        return z
    z=(x-pkg['mean'])/pkg['std']
    raw=network('selector',z)
    s=raw[:,:6]
    X=pkg['X']
    a=raw[:,6:7]+(s-s.mean(1,keepdim=True))@X.T
    if pkg['pair']:a=a+raw[:,7:]@pkg['P'].T
    values,order=torch.sort(a,dim=1,descending=True,stable=True)
    first=values[:,0]
    gap=first-values[:,1]
    code=order[:,0]
    scalars=(torch.stack((first,gap),dim=1)-pkg['mu'])/pkg['sd']
    g=network('gate',torch.cat((z,X[code],scalars),dim=1)).flatten()
    assert torch.isfinite(g).all() and torch.isfinite(a).all()
    return torch.where(g>0,1+code,0),1+code,first,gap,g


def command(out):
    return sha(np.stack([to_libero_actions(x) for x in as_np(out)]).tobytes())


def evidence(p,args):
    details=[]
    out=p.plan(args,details=details)
    assert torch.isfinite(p.features).all() and torch.isfinite(out).all()
    assert torch.isfinite(p.last_normalized).all() and len(details)==2
    assert p.calls==[(k,PHYS[k]) for k in sum(p.batch_slots,[])]
    return dict(ids=p.ids,features=hext(p.features),slots=p.batch_slots,calls=p.calls,
        velocities=[hext(d[-2]) for d in details],steps=[hext(d[-1]) for d in details],
        noise=hext(args[-1]),normalized=hext(p.last_normalized),physical=hext(out),command=command(out))


def fixtures(p,obs):
    yield 'B4',inputs(p,obs,4),None
    yield 'B4_pad',inputs(p,obs,2),[0,1]
    for i in range(4):
        yield 'B1_'+str(i),p.inputs(obs['images'][i:i+1],obs['states'][i:i+1],[obs['prompts'][i]]),None


def legacy(p,obs):
    assert digest(R15_PACKAGE)==read(R15/'plans/deployment.json')['spec']['router_sha256']
    base=with_r15(p,False)
    fast=with_r15(p,True)
    checked={}
    for name,args,active in fixtures(p,obs):
        base.active=fast.active=active
        a=evidence(base,args)
        b=evidence(fast,args)
        assert a==b,('R15 optimized mismatch',name,a,b)
        checked[name]=a
    return dict(status='PASS',source=digest(dynamic16.__file__),original=digest(dynamic15.__file__),
                fixture=digest(INPUT),package=digest(R15_PACKAGE),compared=checked)


def two_stage(p,obs,pkg_path):
    pkg=torch.load(pkg_path,map_location='cpu',weights_only=True)
    pkg={k:({a:b.to(p.device) for a,b in v.items()} if k in ('selector','gate') else
              v.to(p.device) if torch.is_tensor(v) else v) for k,v in pkg.items()}
    reference=with_r15(p,False)
    checked={}
    for name,args,active in fixtures(p,obs):
        reference.active=p.active=active
        try:
            a=evidence(p,args)
            ids,u,first,gap,gate=independent(pkg,p.features)
            z=p.router.normalize(p.features)
            actual=p.router.propose(z)
            for want,got in zip((u,first,gap),actual,strict=True):bitcheck(want,got)
            bitcheck(gate,p.router.accept(z,*actual))
            assert p.ids==ids.tolist()==p.router(p.features).tolist()
            reference.force=ids.tolist()
            b=evidence(reference,args)
            assert a==b,('R16 reference mismatch',name,a,b)
            checked[name]=dict(a,proposal=u.tolist(),score=first.tolist(),gap=gap.tolist(),gate=gate.tolist())
        finally:
            p.active=None
    return checked


def offline(p,stage):
    path=R15/'labels/dev/00000.npz'
    assert digest(path)==read(R15/'checks/labels.json')['files']['labels/dev/00000.npz']
    expected=read(region(stage)/'results/offline.json')['dev_ids']
    args=labels.Input().args(p,'dev',0)
    out=p.plan(args)
    with np.load(path,allow_pickle=False) as z:
        assert z['x'][:4].tobytes()==as_np(p.features).tobytes()
        assert p.ids==expected[:4]
        for i,k in enumerate(p.ids):
            pos,=np.flatnonzero(z['u'][i]==k)
            assert as_np(out[i]).tobytes()==z['physical'][i,pos].tobytes()
            assert as_np(p.last_normalized[i]).tobytes()==z['normalized'][i,pos].tobytes()
    return dict(fixture=digest(path),features=hext(p.features),ids=p.ids,normalized=hext(p.last_normalized),
                physical=hext(out),command=command(out))


@torch.inference_mode()
def certify(p,stage,g):
    root=region(stage)
    check=root/'checks'
    old=read(BASE14/'checks/actual_trace.json')['BS2-42']
    assert old['status']=='PASS' and old['fixture']==digest(INPUT) and old['model']==SHA
    assert old['stack']==stack() and not p.legacy
    assert MAP[g]['visible']=='GPU-'+str(torch.cuda.get_device_properties(0).uuid)
    obs=torch.load(INPUT,map_location='cpu',weights_only=True)
    proof=dict(signature=make(stage),fixture=digest(INPUT),reference=digest(BASE14/'checks/actual_trace.json'))
    proof['R15']=legacy(p,obs)
    print('R15 original and optimized B1/B4 bitwise PASS',flush=True)
    proof['R16']=two_stage(p,obs,root/'weights/router.pt')
    proof['offline']=offline(p,stage)
    print('R16 independent heads, replay and dev bitwise PASS',flush=True)
    # Reuse the R15 hook suite with the new prefill interception point. This
    # checks actual original K/V reads and the attention/FFN physical modules.
    with patch.object(dynamic15,'labels_features',dynamic16):
        def test(n,force):return dynamic15.compare(p,obs,n,force)
        uniform={}
        for k in range(21):
            item=test(4,[k]*4)
            if k<2:assert item['trace']==old['traces']['4'][('P42','BS2-42')[k]]
            uniform[str(k)]=item
        proof['all_paths']=uniform
        mixed=[0,1,PATHS.index((1,3,5)),PATHS.index((2,4,6))]
        proof['mixed']=[test(4,mixed[i:]+mixed[:i]) for i in range(4)]
        proof['padded']=[test(n,mixed[4-n:]+mixed[:4-n]) for n in (1,2,3)]
        proof['learned']=[test(n,None) for n in (4,3,2,1)]
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in p.net.modules())
    path=check/'anchor.json'
    card=check/f'gpu{g}.json'
    with (check/'anchor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        # JSON round trip canonicalizes Python (slot,index) tuples.
        import json
        proof=json.loads(json.dumps(proof,allow_nan=False))
        if path.exists() and read(path)!=proof:
            assert read(path)['signature']==proof['signature'],'deployment signature drift'
            failure=check/f'device_mismatch_{g}_{os.getpid()}.json'
            atomic(failure,proof)
            print('R16 cross-device mismatch',failure,flush=True)
            raise SystemExit(74)
        if not path.exists():atomic(path,proof)
        receipt=dict(status='PASS',device=P['topology'][g],signature=proof['signature'],anchor_sha256=digest(path))
        if card.exists():assert read(card)==receipt
        else:atomic(card,receipt)
    print('21 masks, B4 mixed and padding, historical traces, reload and GPU match PASS',card,flush=True)
    return card


@torch.inference_mode()
def main(first):
    g=int(os.environ['R08_GPU'])
    if occupancy(g).get('available_mib',0)<10600:raise SystemExit(75)
    require(g)
    assert digest(WEIGHT)==SHA
    p=Dynamic(R15_PACKAGE if first else D/'weights/router.pt',legacy=first)
    if first:
        old=read(BASE14/'checks/actual_trace.json')['BS2-42']
        assert old['stack']==stack()
        r=legacy(p,torch.load(INPUT,map_location='cpu',weights_only=True))
        atomic(D/'checks/r15_equivalence.json',dict(r,uuid=MAP[g]['visible']))
        print('R15 B1/B4 bitwise PASS',flush=True)
    else:certify(p,'formal',g)
    print('Peak MiB',torch.cuda.max_memory_allocated()/2**20,'free MiB',torch.cuda.mem_get_info()[0]/2**20,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--r15',action='store_true')
    try:main(parser.parse_args().r15)
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            traceback.print_exc()
            raise SystemExit(75)
        raise
