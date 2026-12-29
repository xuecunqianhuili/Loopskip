"""Cross-process release gate. Record K/V reads and true per-step executions."""
import os,sys,fcntl,torch
from unittest.mock import patch
from evalproto import *
from model_step0 import stack_gate,fixtures,evidence,check_head,eq,portable
import dynamic15,dynamic21,dynamic17
from dynamic21 import Dynamic,LOGICAL21
from step0c import hext,inputs,bitcheck,as_np,INPUT
from adapter.eval_libero import to_libero_actions

@torch.inference_mode()
def check(p,obs,full):
    ref=dynamic17.Dynamic.__new__(dynamic17.Dynamic)
    ref.__dict__=p.__dict__.copy()
    ref.host={n:torch.empty(n,dtype=torch.long,pin_memory=True) for n in (1,4)}
    ref.collection=False
    old=read(D.parent/'R17/checks/anchor.json')['R17']
    proof={}
    for name,args,active in fixtures(p,obs):
        p.active=ref.active=active
        p.override=[42]*len(args[-1])
        a=evidence(p,args)
        head=check_head(p)
        assert head['decision']==p.ids
        assert a==evidence(ref,args)
        assert head==check_head(ref)
        eq(p.features,ref.features)
        assert portable(a)==old[name]['actual'] and old[name]['feature']==hext(p.features)
        assert old[name]['head']==portable(head)
        p.override=None
        proof[name]=dict(actual=a,head=head,features=hext(p.features))
        if p.budget is not None:
            adaptive=evidence(p,args)
            proof[name].update(adaptive=adaptive,choices=p.adaptive,scores=[v.tolist() for v in (p.q39,p.q42,p.q45)])
            for tier in (39,45):
                p.override=[tier]*len(args[-1])
                forced=evidence(p,args)
                assert all(q==(tier-39)//6*20+20+u for q,u in zip(p.ids,p.proposal.tolist()))
                proof[name][str(tier)]=forced
            p.override=None
        if name=='B1_0':
            static=dynamic15.as_static(p)
            frame=static.prefill(args)
            checks=[]
            for k in range(61) if full else [0,1,21,60]:
                p.force=[k];details=[];exp=[]
                out=p.plan(args,details=details)
                static.path_key=LOGICAL21[k]
                truth=static.act(frame,details=exp)
                bitcheck(out,truth)
                for s,t in zip(details,exp,strict=True):
                    for x,y in zip(s,t,strict=True):bitcheck(x,y)
                assert p.calls==static.calls and p.batch_slots==LOGICAL21[k]
                assert to_libero_actions(as_np(out[0])).tobytes()==to_libero_actions(as_np(truth[0])).tobytes()
                checks.append([k,hext(out),hext(p.last_normalized)])
            p.force=None;proof['staticB1']=checks
    p.active=ref.active=None
    traces=read(BASE14/'checks/actual_trace.json')['BS2-42']['traces']['4']
    paths=PATHS+PATHS[1:]+PATHS[1:]
    with patch.object(dynamic15,'labels_features',dynamic21),patch.object(dynamic15,'LOGICAL',LOGICAL21),patch.object(dynamic15,'PATHS',paths):
        def test(n,ids):return dynamic15.compare(p,obs,n,ids)
        for k in range(61) if full else [0,1,21,60]:
            x=test(4,[k]*4)
            if k<2:assert x['trace']==traces[('P42','BS2-42')[k]]
            proof['uniform'+str(k)]=x
            if k%10==0:print('static B4 pass',k,flush=True)
        mix=[21,0,60,9]
        proof['mixed']=[test(4,mix[i:]+mix[:i]) for i in range(4)]
        proof['padding']=[test(n,mix[4-n:]+mix[:4-n]) for n in (1,2,3)]
        proof['natural']=[test(n,None) for n in (4,3,2,1)]
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in p.net.modules())
    return portable(proof)

@torch.inference_mode()
def certify(p,stage,g):
    collect=p.collection
    assert collect==(stage=='collection')
    prefix='collection_' if collect else ''
    sig=read('plans/collection.json' if collect else 'plans/deployment.json')['signature']
    base=D/'checks';path=base/(prefix+'anchor.json');card=base/f'{prefix}gpu{g}.json'
    obs=stack_gate(p,g)
    # Each cold load replays R17 and the boundary and mixed cases. First cross-card
    # qualification also covers all 61 paths at B1 and B4.
    full=collect and not card.exists()
    print('stack PASS',g,sig,'full',full,flush=True)
    data=check(p,obs,full)
    with (base/'anchor.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if path.exists():
            truth=read(path)
            assert truth['signature']==sig
            for k,v in data.items():
                w=truth['data'][k]
                if k=='staticB1':w=[w[z[0]] for z in v] if collect else w
                assert v==w,('cross-device drift',g,k)
        else:
            assert full or not collect
            atomic(path,dict(signature=sig,data=data))
        atomic(card,dict(status='PASS',signature=sig,device=P['topology'][g],uuid=MAP[g]['visible'],anchor_sha256=digest(path)))
    print('certified',card,torch.cuda.max_memory_reserved()/2**20,flush=True)
    return card

if __name__=='__main__':
    g=int(os.environ['R08_GPU']);require(g);rendering()
    p=Dynamic()
    obs=stack_gate(p,g)
    print('F5 loaded',g,torch.cuda.max_memory_reserved()/2**20)
    data=check(p,obs,True)
    atomic(D/f'checks/preflight{g}.json',dict(proof=canonical(data),peak=torch.cuda.max_memory_reserved()/2**20))
