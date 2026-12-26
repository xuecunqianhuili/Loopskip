"""Cold-load R17 bitwise deployment gate and GPU-specific certification."""
import fcntl, os, traceback
from unittest.mock import patch
import torch

from evalproto import D,BASE14,digest,read,atomic,make,P,PATHS,LOGICAL,region,occupancy,require
from dynamic17 import Dynamic,R16_PACKAGE,with_r16
from model_step0 import (check_head,evidence,eq,fixtures,independent,portable,stack_gate,source)
from step0c import INPUT,hext
import dynamic15,dynamic17


def immutable(p,reference,path):
    """Check both the raw archive and the on-device model, including every buffer."""
    old=reference.router.state_dict()
    new=p.router.state_dict()
    assert set(old)==set(new)
    trainable={'gate.2.weight','gate.2.bias'}
    assert trainable < set(old)
    raw=torch.load(path,map_location='cpu',weights_only=True)
    for k in old:
        if k not in trainable:eq(old[k],new[k])
        network,_,key=k.partition('.')
        value=raw[network][key] if key else raw[network]
        eq(value,new[k])
        assert new[k].dtype==torch.float32 and torch.isfinite(new[k]).all()
    return dict(base=digest(R16_PACKAGE),package=digest(path),fixed=sorted(set(old)-trainable),
                fitted=sorted(trainable))


def features_and_steps(p,obs,reference):
    """Recompute all 20 scores and both Gates with a stable full sort and linear ops.
    The R16 executor then serves the independently calculated R17 path.
    """
    base=read(D/'checks/model_step0.json')
    assert base['status']=='PASS' and base['source']==source()
    checked={}
    for name,args,active in fixtures(p,obs):
        reference.active=p.active=active
        try:
            a=evidence(p,args)
            new=check_head(p)
            assert new['decision']==a['ids']
            old=independent(reference.router,p.features)
            for t,want in zip((p.scores,p.proposal,p.score,p.gap,p.h),old[:5],strict=True):
                eq(t,want)
            ref=base['fixtures'][name]
            assert ref['feature']==hext(p.features) and ref['head']['h']==new['h']
            assert ref['head']['scores']==new['scores'] and ref['head']['decision']==old[-1].tolist()
            assert old[-2].tolist()==[v['gate'] for v in ref['head']['rows']]
            assert torch.isfinite(p.features).all()
            reference.force=new['decision']
            assert a==evidence(reference,args),('R16 original executor mismatch',name)
            eq(p.features,reference.features)
            static={}
            if name.startswith('B1_'):
                for k,key in enumerate(('P42','BS2-42')):
                    p.force=[k]
                    fixed=evidence(p,args)
                    assert portable(fixed)==ref['static'][key]
                    assert fixed['slots']==LOGICAL[k]
                    static[key]=fixed
            checked[name]=dict(actual=a,head=new,static=static,feature=hext(reference.features),
                               old_gate=old[-2].tolist(),old_ids=old[-1].tolist())
        finally:
            reference.active=reference.force=p.active=p.force=None
    return checked


@torch.inference_mode()
def certify(p,stage,g):
    root=region(stage)
    check=root/'checks'
    assert not p.collection and p.force is None and p.collect and p.active is None
    obs=stack_gate(p,g)
    old=read(BASE14/'checks/actual_trace.json')['BS2-42']
    proof=dict(signature=make(stage),fixture=digest(INPUT),reference=digest(BASE14/'checks/actual_trace.json'),
               step0=digest(D/'checks/model_step0.json'))
    ref=with_r16(p)
    proof['tensors']=immutable(p,ref,root/'weights/router.pt')
    proof['R17']=features_and_steps(p,obs,ref)
    print('R17 B1/B4 proposals, hidden states, FP32 Gate and solver states bitwise PASS',flush=True)
    # R15 captures K/V reads and physical attention/FFN entry, compares every
    # active slot against a same-slot static replay with the R14C executor.
    with patch.object(dynamic15,'labels_features',dynamic17):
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
    assert p.force is None and p.active is None and p.timer is None
    path=check/'anchor.json'
    card=check/f'gpu{g}.json'
    with (check/'anchor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        proof=portable(proof)
        if path.exists() and read(path)!=proof:
            assert read(path)['signature']==proof['signature'],'deployment signature drift'
            failure=check/f'device_mismatch_{g}_{os.getpid()}.json'
            atomic(failure,proof)
            print('R17 cross-device mismatch',failure,flush=True)
            raise SystemExit(74)
        if not path.exists():atomic(path,proof)
        receipt=dict(status='PASS',device=P['topology'][g],signature=proof['signature'],anchor_sha256=digest(path))
        if card.exists():assert read(card)==receipt
        else:atomic(card,receipt)
    print('21 masks, B4 mixed and padding, historical traces, reload and GPU match PASS',card,flush=True)
    return card


@torch.inference_mode()
def main():
    g=int(os.environ['R08_GPU'])
    if occupancy(g).get('available_mib',0)<10600:raise SystemExit(75)
    require(g)
    p=Dynamic(D/'weights/router.pt')
    certify(p,'formal',g)
    print('Peak MiB',torch.cuda.max_memory_allocated()/2**20,'free MiB',torch.cuda.mem_get_info()[0]/2**20,flush=True)

if __name__=='__main__':
    try:main()
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            traceback.print_exc()
            raise SystemExit(75)
        raise
