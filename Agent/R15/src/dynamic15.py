"""R15. One joint decision per row, one unchanged B4 solve, original K/V indices."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import fcntl, os
import numpy as np
import torch
from adapter.eval_libero import to_libero_actions
from loopedwam.models import elastic
from inference import Resident as R10Resident
from paths14b import Resident as Static, WEIGHT, SHA
from router import load_router, PATHS
from evalproto import LOGICAL, PHYS, P, D, BASE14, raw_sha, canonical, atomic, read, digest, MAP, region, make
from step0c import bitcheck, as_np, hext, sha, Reads, ROUNDS, INPUT, inputs, stack
import labels_features


def dispatch(ids,active,device):
    """Construct both physical paths and all row masks once, with no per-layer host readback."""
    assert len(ids) in (1,4) and active and sorted(set(active))==list(active)
    assert all(0<=ids[i]<21 for i in active)
    paths={i:LOGICAL[ids[i]] for i in active}
    physical=[sorted(set().union(*(r[j] for r in paths.values()))) for j in (0,1)]
    masks={}
    if len(ids)>1:
        keys=[]; flags=[]
        for j,row in enumerate(physical):
            for s in row:
                if 3<=s<=8:
                    f=[i in paths and s in paths[i][j] for i in range(4)]
                    if not all(f):
                        keys.append((j,s))
                        flags.append(f)
        if keys:
            packed=torch.tensor(flags,dtype=torch.bool,device=device).reshape(-1,4,1,1)
            masks=dict(zip(keys,packed.unbind(0),strict=True))
    return physical,masks


def velocity(net,z,tau,cond,cache,native,indices,j,masks,calls,timer):
    mot,expert=net.student,net.student_action
    _,mask,text_kv=cond
    t=expert.time_embedding(elastic.sinusoidal_embedding_1d(expert.freq_dim,native))
    tmod=expert.time_projection(t).unflatten(1,(6,expert.hidden_dim))
    tmod=tmod+net.step_condition(tau.new_full(tau.shape,.5))
    if timer:timer.stepmark('time_step_condition')
    x=expert.action_encoder(z)
    if timer:timer.stepmark('input_projection')
    freqs=expert.get_freqs(z.shape[1])
    schedule=mot.virtual_schedule()
    if timer:timer.stepmark('indices')
    for slot in indices:
        if timer:timer.visit(slot)
        index=schedule[slot][1]
        use=masks.get((j,slot))
        # Ended rows were statically filled in R10Resident.predict_many. A live row
        # skipping a mixed block supplies a zero placeholder and preserves x exactly.
        source=x if use is None else torch.where(use,x,0.)
        y=elastic._block(mot,index,slot,source,freqs,tmod,mask,*cache,text_kv)
        x=y if use is None else torch.where(use,y,x)
        if calls is not None:calls.append((slot,index))
    if timer:timer.stepmark(timer.group)
    result=expert.post(x)
    if timer:timer.stepmark('output_projection')
    return result


class Dynamic(Static):
    def __init__(self,package):
        super().__init__(case='R15',route='P42')
        self.router=load_router(package,self.device)
        self.route='R15'
        self.k=4
        self.active=None
        self.timer=None
        self.force=None
        self.trace_calls=True
        self.receipts={}

    @torch.inference_mode()
    def plan(self,args,events=None,details=None):
        timer=self.timer
        if timer:
            start=len(timer.gpu)
            events=timer.events[start:start+3]
        frame=labels_features.prefill(self,args,events=events)
        if timer:timer.gpu.extend(['vae','vision_context'])
        z=frame.z
        active=list(range(len(z))) if self.active is None else self.active
        x=labels_features.pool(frame)
        if timer:timer.mark('pool')
        ids=self.router(x).tolist() if self.force is None else self.force
        if timer:timer.mark('normalize_mlp_select')
        self.ids=ids
        self.features=x
        paths,masks=dispatch(ids,active,z.device)
        if timer:timer.mark('dispatch')
        self.batch_slots=paths
        self.calls=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            times,deltas=self.net.parent.infer_action_scheduler.build_inference_schedule(2,z.device,z.dtype,shift_override=1.)
            if timer:timer.mark('scheduler')
            for j,indices in enumerate(paths):
                if timer:timer.newstep(j)
                z0=z
                tau=(times[j]/1000).expand(len(z))
                v=velocity(self.net,z,tau,frame.cond,frame.cache,times[j].expand(len(z)),
                           indices,j,masks,self.calls if self.trace_calls else None,timer)
                z=z+v*deltas[j]
                if timer:timer.stepmark('update')
                if details is not None:details.append((times[j],deltas[j],z0,v,z))
        self.last_normalized=z
        physical=self.action.backward(z)
        if timer:timer.mark('inverse_minmax')
        return physical

    @torch.inference_mode()
    def predict_many(self,inputs,keys):
        assert self.force is None and self.timer is None and self.trace_calls
        self.active=sorted(self.slots[k] for k in keys)
        try:
            outputs=R10Resident.predict_many(self,inputs,keys)
            assert self.calls==[(k,PHYS[k]) for k in sum(self.batch_slots,[])]
            assert self.last_normalized.shape==(4,8,7) and self.last_normalized.dtype==torch.float32
            normalized=as_np(self.last_normalized)
            assert np.isfinite(normalized).all()
            self.receipts={}
            for _,meta in outputs:
                i=meta['slot']
                path=LOGICAL[self.ids[i]]
                trace=dict(U=list(PATHS[self.ids[i]]),steps_slots=path,last_depth=len(path[1]),
                           logical_calls=42,batch_slots=self.batch_slots,physical_calls=len(self.calls))
                self.receipts[i]=trace
                meta.update(action_blocks=42,route='R15',normalized_sha256=raw_sha(normalized[i]),**trace)
            return outputs
        finally:
            self.active=None


def as_static(p,case='P42'):
    """Use the exact frozen R14C implementation on the same frozen weights."""
    q=Static.__new__(Static)
    q.__dict__=p.__dict__.copy()
    q.set_route(case)
    return q


# Adapted from R14C step0c.capture. Intercept the feature-producing prefill.
def capture(p,args):
    """Actual inference. Hook distinct q/FFN modules, prefill count and K/V reads per evaluation."""
    trace={'video_attn':[],'video_ffn':[],'prefills':0,'steps':[]}
    details=[]
    steps=trace['steps']
    mot=p.net.parent.mot
    original=labels_features.prefill
    def audited(*a,**kw):
        trace['prefills']+=1
        frame=original(*a,**kw)
        k,v,att=frame.cache
        assert len(k)==len(v)==30
        return frame._replace(cache=(Reads(k,steps,'read_k'),Reads(v,steps,'read_v'),att))
    def boundary(mod,inputs):
        steps.append(dict(d=inputs[0],read_k=[],read_v=[],attn=[],ffn=[],slot=[],physical=[],round=[]))
    block=elastic._block
    def entering(student,index,slot,*args,**kwargs):
        assert student is p.net.student
        stage,phys=student.virtual_schedule()[slot]
        assert phys==index
        s=steps[-1]
        s['slot'].append(slot)
        s['physical'].append(index)
        s['round'].append(stage[1] if stage[0]=='core' else stage[0])
        return block(student,index,slot,*args,**kwargs)
    def tap(scope,name,i):
        def observe(mod,inputs):
            (trace if scope=='video' else steps[-1])[name].append(i)
        return observe
    with ExitStack() as context:
        context.enter_context(patch.object(elastic,'_block',entering))
        context.enter_context(patch.object(labels_features,'prefill',audited))
        context.enter_context(p.net.step_condition.register_forward_pre_hook(boundary))
        for scope,expert in [('video',mot.mixtures['video']),('action',p.net.student_action)]:
            prefix='video_' if scope=='video' else ''
            for i,b in enumerate(expert.blocks):
                context.enter_context(b.self_attn.q.register_forward_pre_hook(tap(scope,prefix+'attn',i)))
                context.enter_context(b.ffn.register_forward_pre_hook(tap(scope,prefix+'ffn',i)))
        out=p.plan(args,details=details)
    assert torch.isfinite(out).all() and out.shape==(4,8,7)
    assert len(details)==len(steps)==p.n
    for s,(t,dt,z0,v,z) in zip(steps,details,strict=True):
        d=s['d']
        bitcheck(d,d.new_full((4,),1/p.n))
        s.update(t=float(t),dt=float(dt),d=float(d[0]),
                 input=hext(z0),v=hext(v.float()),v_native=hext(v),v_dtype=str(v.dtype),z=hext(z))
    bitcheck(details[-1][-1],p.last_normalized)
    cmd=np.stack([to_libero_actions(x) for x in as_np(out)])
    trace.update(physical=hext(out),command=sha(cmd.tobytes()),
                 normalized_sha256=[sha(x.tobytes()) for x in as_np(p.last_normalized)])
    return out,cmd,details,trace



def inspect_actual(trace,physical):
    assert trace['prefills']==1 and trace['video_attn']==trace['video_ffn']==PHYS
    assert len(trace['steps'])==2
    for j,(s,order) in enumerate(zip(trace['steps'],physical,strict=True)):
        assert s['slot']==s['read_k']==s['read_v']==order==sorted(set(order))
        assert s['attn']==s['ffn']==s['physical']==[PHYS[k] for k in order]
        assert s['round']==[ROUNDS[k] for k in order]
        assert s['t']==1000-500*j and s['d']==.5 and s['dt']==-.5
    assert len(physical[1])>=27 and set(range(9,30))<=set(physical[1])


@torch.inference_mode()
def compare(p,obs,n,forced,active=None):
    args=inputs(p,obs,n)
    active=list(range(n)) if active is None else active
    assert set(active)==set(range(n))
    p.force=forced
    p.active=active
    try:
        out,cmd,steps,tr=capture(p,args)
    finally:
        p.force=p.active=None
    ids=p.ids
    physical=[sorted(set().union(*(set(LOGICAL[ids[i]][j]) for i in active))) for j in range(2)]
    inspect_actual(tr,physical)
    # A separate static prefill uses the original uninstrumented R14C code.
    static=as_static(p)
    ref=static.prefill(args)
    comparisons=[]
    for k in sorted(set(ids[i] for i in active)):
        if k in (0,1):
            static.set_route(('P42','BS2-42')[k])
            assert static.spec['steps_slots']==LOGICAL[k]
        else:
            static.path_key=LOGICAL[k]
        exp=[]
        truth=static.act(ref,details=exp)
        assert static.calls==[(s,PHYS[s]) for s in sum(LOGICAL[k],[])]
        for i in active:
            if ids[i]!=k:continue
            bitcheck(out[i],truth[i])
            assert cmd[i].tobytes()==to_libero_actions(as_np(truth[i])).tobytes()
            for a,b in zip(steps,exp,strict=True):
                for u,v in zip(a,b,strict=True):
                    bitcheck(u[i] if u.ndim else u,v[i] if v.ndim else v)
            comparisons.append(dict(slot=i,U=list(PATHS[k]),path=LOGICAL[k],command=sha(cmd[i].tobytes()),
                physical=hext(truth[i]),v=[hext(s[-2][i]) for s in exp],z=[hext(s[-1][i]) for s in exp]))
    assert len(comparisons)==len(active)
    return dict(active=active,features=hext(p.features),ids=ids,comparisons=comparisons,trace=tr)


@torch.inference_mode()
def offline(p,stage):
    """Recreate the dev fixture with the exact R12A B4 placement and compare selected actions."""
    import labels
    path=(D/'review' if stage=='smoke' else D)/'labels/dev/00000.npz'
    summary=read(region(stage)/'results/offline.json')
    assert summary['package_sha256']==make(stage)['router_sha256']
    args=labels.Input().args(p,'dev',0)
    with np.load(path,allow_pickle=False) as z:
        X=z['x'][:4]
        normalized=z['normalized'][:4]
        physical=z['physical'][:4]
        u=z['u'][:4]
    out=p.plan(args)
    assert X.shape==(4,7176) and X.dtype==np.float32
    assert X.tobytes()==as_np(p.features).tobytes()
    expected=p.router(torch.from_numpy(X).to(p.device)).tolist()
    assert p.ids==expected==summary["dev_ids"][:4]
    for i,k in enumerate(expected):
        pos,=np.flatnonzero(u[i]==k)
        assert as_np(out[i]).tobytes()==physical[i,pos].tobytes()
        assert as_np(p.last_normalized[i]).tobytes()==normalized[i,pos].tobytes()
    return dict(fixture=digest(path),features=hext(p.features),ids=expected,normalized=hext(p.last_normalized),
                physical=hext(out),command=sha(np.stack([to_libero_actions(x) for x in as_np(out)]).tobytes()))


@torch.inference_mode()
def certify(p,stage,g):
    """One reference per deployed package. Every new process also checks the full numerical record."""
    root=region(stage)
    check=root/'checks'
    check.mkdir(parents=True,exist_ok=True)
    old=read(BASE14/'checks/actual_trace.json')['BS2-42']
    assert old['status']=='PASS' and old['fixture']==digest(INPUT) and old['model']==SHA
    assert old['stack']==stack()
    assert PATHS[0]==() and PATHS[1]==(1,2,3) and len(PATHS)==len(LOGICAL)==21
    assert MAP[g]['visible']=='GPU-'+str(torch.cuda.get_device_properties(0).uuid)
    obs=torch.load(INPUT,map_location='cpu',weights_only=True)
    evidence=dict(signature=make(stage),fixture=digest(INPUT),reference=digest(BASE14/'checks/actual_trace.json'))
    evidence['offline']=offline(p,stage)
    print('offline reload PASS',evidence['offline'],flush=True)
    uniform={}
    for k in range(21):
        result=compare(p,obs,4,[k]*4)
        if k in (0,1):
            assert result['trace']==old['traces']['4'][('P42','BS2-42')[k]],('R14C mismatch',k)
        uniform[str(k)]=result
    evidence['all_paths']=uniform
    mixed=[0,1,PATHS.index((1,3,5)),PATHS.index((2,4,6))]
    evidence['mixed']=[compare(p,obs,4,mixed[i:]+mixed[:i]) for i in range(4)]
    evidence['padded']=[compare(p,obs,n,mixed[4-n:]+mixed[:4-n]) for n in (1,2,3)]
    evidence['learned']=[compare(p,obs,n,None) for n in (4,3,2,1)]
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in p.net.modules())
    path=check/'anchor.json'
    card=check/f'gpu{g}.json'
    with (check/'anchor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists() and read(path)!=evidence:
            assert read(path)['signature']==evidence['signature'],'deployment signature drift'
            failure=check/f'device_mismatch_{g}_{os.getpid()}.json'
            atomic(failure,evidence)
            print('R15 cross-device mismatch',failure,flush=True)
            raise SystemExit(74)
        atomic(path,evidence)
        atomic(card,dict(status='PASS',device=P['topology'][g],signature=evidence['signature'],anchor_sha256=digest(path)))
    print('21 masks, B4 mixed and padding, historical traces, reload and GPU match PASS',card,flush=True)
    return card
