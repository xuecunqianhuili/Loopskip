"""Original-slot R21C inference, based on R21B dynamic21 and R15 feature extraction.

The mutable request state belongs to one resident instance. A prepared frame
can be reused only for an offline, same-state demonstration pair.
"""
import hashlib
import os
from copy import copy
from pathlib import Path

import numpy as np
import torch
from common import OFFICIAL_MODEL, OFFICIAL_STATS, OFFICIAL_SHA, OFFICIAL_STATS_SHA, VAE, DATA, digest, read
from inference import Resident as Base
from paths14b import Resident as Static, WEIGHT, SHA
from labels_features import pool, static_f5 as taps
from loopedwam.models import elastic
from loopedwam.data.normalizer import load_normalizers, MODES
from loopedwam.data.text import TextCache
import demo_blockc as bc

D=Path(__file__).resolve().parents[1]
PRELUDE=((0,0),(1,1),(2,2))
NOISE={8:'4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394',
       32:'dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5'}
def _sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()

def _native(p):
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        raise RuntimeError('R08C must be started with CUBLAS_WORKSPACE_CONFIG=:4096:8')
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    p.device=torch.device('cuda:0')
    p.action_horizon,p.exec_prefix,p.noise_seed=32,10,42
    p.slots={}
    net,raw=elastic.load_elastic(OFFICIAL_MODEL,VAE,device='cpu')
    del raw
    p.net=net.eval().requires_grad_(False).to(p.device)
    p.vae=net.parent.vae
    assert net.end_prefix==10 and net.parent.action_dim==7 and MODES['libero']=='min/max'
    norms=load_normalizers(OFFICIAL_STATS,'min/max')
    for norm in norms.values():
        norm.offset=norm.offset.to(p.device)
        norm.scale=norm.scale.to(p.device)
    p.action,p.state=norms['action'],norms['state']
    p.text=TextCache(DATA/'text')
    p.pad_prompt=read(DATA/'prompts.json')[-1]
    p.pad_image=torch.zeros((3,224,448))
    p.pad_state=np.zeros(net.parent.proprio_dim,np.float32)

class Dynamic(Base):
    def __init__(self,case='engineering',router=None,price=0.,native=False):
        self.native=bool(native)
        weight,expected=(OFFICIAL_MODEL,OFFICIAL_SHA) if native else (WEIGHT,SHA)
        actual=digest(weight)
        assert actual==expected and digest(OFFICIAL_STATS)==OFFICIAL_STATS_SHA
        self.assets=dict(policy=str(weight.resolve()),sha256=actual,stats=str(OFFICIAL_STATS.resolve()),
                         stats_sha256=OFFICIAL_STATS_SHA,vae=str(VAE.resolve()))
        if native:
            _native(self)
        else:
            ref=Static(case=case,route='P42')
            self.__dict__.update(vars(ref))
        assert all(not p.requires_grad and p.dtype==torch.float32 for p in self.net.parameters())
        assert not any('lora' in k.lower() or 'aux' in k or 'future_head' in k for k in self.net.state_dict())
        assert len(self.net.student_action.blocks)==len(self.net.parent.video_expert.blocks)==12
        for m in (self.net.student,self.net.parent.mot):
            assert tuple(i for _,i in m.virtual_schedule())==bc.PHYS
        assert torch.cuda.device_count()==1 and os.environ['WAM_EVAL_GRAPHS']=='0'
        assert not torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
        self.n,self.k=2,4
        self.timer=self.active=self.force=None
        self.features=self.scores=self.noise=None
        self.receipts={}
        self.trace_calls=True
        self.row_masks=torch.tensor([[bool(m>>i&1) for i in range(4)] for m in range(16)],
                device=self.device,dtype=torch.bool).reshape(16,4,1,1).unbind()
        self.host={n:torch.empty((n,25),dtype=torch.bool,pin_memory=True) for n in (1,4)}
        self.ready=torch.cuda.Event()
        self.switch(case,router,price)
        self.load_peak_mib=torch.cuda.max_memory_reserved()/2**20

    def switch(self,case,router,price):
        assert self.active is None and self.force is None
        self.case=self.route=case
        self.mode='Fixed42' if case=='Fixed42' else 'Adaptive'
        self.router=router
        self.price=float(price)
        if not np.isfinite(self.price) or self.price<0:
            raise ValueError('invalid global price')
        return self

    def inputs(self,images,states,prompts):
        if not self.native:
            return Base.inputs(self,images,states,prompts)
        ctx,mask=zip(*(self.text(p) for p in prompts))
        n=len(images)
        assert n in (1,4) and self.noise_seed==42
        g=torch.Generator(device='cpu').manual_seed(42)
        noise=torch.randn((1,32,7),device='cpu',generator=g,dtype=torch.float32)
        return (images.to(self.device,dtype=torch.float32),states.to(self.device,dtype=torch.float32),
                torch.stack(ctx).to(self.device,dtype=torch.float32),torch.stack(mask).to(self.device),
                noise.repeat(n,1,1).to(self.device))

    @torch.inference_mode()
    def prefill(self,args):
        images,state,ctx,mask,z=args
        n,h=len(z),self.action_horizon
        assert n in (1,4) and images.shape==(n,3,224,448) and state.shape==(n,8)
        assert z.shape==(n,h,7) and z.dtype==torch.float32
        parent=self.net.parent
        with torch.autocast('cuda',dtype=torch.bfloat16):
            latent=parent.encode_image(images)
            proprio=self.state.forward(state)
            context,cm=parent._append_proprio_to_context(ctx,mask,proprio)
            video=parent.video_expert.prepare(x=latent,timestep=latent.new_zeros(n),
                context=context,context_mask=cm,action=None,fuse_vae_embedding_in_latents=True)
            length=video[0].shape[1]
            assert length==video[9]==392
            att=parent._build_mot_attention_mask(length,h,video[9],latent.device)
            observed=dict(text=ctx,text_mask=mask,proprio=proprio)
            keys,vals=taps._video_with_taps(parent.mot,video,att[:length,:length],observed)
        assert len(keys)==len(vals)==30
        frame=taps.Frame(z,(context,cm),(keys,vals,att[length:,:]),observed)
        self.features=pool(frame)
        return frame

    def _route(self,n):
        self.scores=self.decoded=None
        if self.router is not None:
            with torch.autocast('cuda',enabled=False):
                self.scores=self.router(self.features)
                if self.scores.dtype!=torch.float32 or self.scores.shape!=(n,30):
                    raise ValueError('router must return FP32 [N,30]')
                answer,ok=bc._tensor(self.scores,self.price,self.mode)
                ok=ok & self.features.isfinite().all(dim=1,keepdim=True)
                self.host[n].copy_(torch.cat((answer,ok),dim=1),non_blocking=True)
                self.ready.record()
        elif self.force is None:
            raise RuntimeError('missing router or engineering mask')

    def _choose(self,n,active):
        if self.router is not None:
            self.ready.synchronize()
            host=self.host[n].tolist()
            if not all(row[-1] for row in host):
                raise ValueError('nonfinite feature or score')
            self.decoded=[bc.pack(row[:24]) for row in host]
            if self.mode=='Fixed42':
                assert all(bc.budget(m)==42 for m in self.decoded)
        ids=list(self.decoded) if self.decoded is not None else [None]*n
        if self.force is not None:
            if len(self.force)!=n:
                raise ValueError('need one mask per original batch slot')
            for i,m in enumerate(self.force):
                if m is not None:
                    ids[i]=bc.validate(m)
        self.ids=ids
        self.batch_slots,steps,masks=bc.dispatch(ids,active,self.row_masks)
        return steps,masks

    @torch.inference_mode()
    def solve(self,frame,details=None):
        z=frame.z
        n,h=len(z),self.action_horizon
        active=list(range(n)) if self.active is None else self.active
        self.noise=z
        self._route(n)
        self.calls=[]
        mot=self.net.student
        expert=self.net.student_action
        context,cm=frame.cond
        with torch.autocast('cuda',dtype=torch.bfloat16):
            emb=expert.text_embedding(context)
            mask=cm[:,None,:].expand(-1,h,-1)
            text_kv=elastic.cache_text_kv(expert,emb)
            times,deltas=self.net.parent.infer_action_scheduler.build_inference_schedule(
                    2,z.device,z.dtype,shift_override=1.)
            for j in (0,1):
                z0=z
                tau=(times[j]/1000).expand(n)
                native=times[j].expand(n)
                t=expert.time_embedding(elastic.sinusoidal_embedding_1d(expert.freq_dim,native))
                tmod=expert.time_projection(t).unflatten(1,(6,expert.hidden_dim))
                tmod=tmod+self.net.step_condition(tau.new_full(tau.shape,.5))
                x=expert.action_encoder(z)
                freqs=expert.get_freqs(h)
                if j==0:
                    for slot,index in PRELUDE:
                        x=elastic._block(mot,index,slot,x,freqs,tmod,mask,*frame.cache,text_kv)
                        if self.trace_calls:self.calls.append((slot,index))
                    # One host wait after the invariant prefix, before any skippable slot.
                    steps,masks=self._choose(n,active)
                for slot,index in steps[j]:
                    use=masks.get((j,slot))
                    source=x if use is None else torch.where(use,x,0.)
                    y=elastic._block(mot,index,slot,source,freqs,tmod,mask,*frame.cache,text_kv)
                    x=y if use is None else torch.where(use,y,x)
                    if self.trace_calls:self.calls.append((slot,index))
                v=expert.post(x)
                z=z+v*deltas[j]
                if details is not None:details.append((times[j],deltas[j],z0,v,z))
        self.last_normalized=z
        return self.action.backward(z)

    @torch.inference_mode()
    def plan(self,args,events=None,details=None):
        assert events is None
        return self.solve(self.prefill(args),details=details)

    @torch.inference_mode()
    def predict_many(self,inputs,keys):
        assert self.trace_calls and self.active is None
        self.active=sorted(self.slots[k] if k in self.slots else self.slots[k[:2]] for k in keys)
        try:
            outputs=Base.predict_many(self,inputs,keys)
            assert self.calls==[(s,bc.PHYS[s]) for s in sum(self.batch_slots,[])]
            normalized=self.last_normalized.cpu().numpy()
            assert normalized.shape==(4,self.action_horizon,7) and normalized.dtype==np.float32
            features=self.features.cpu().numpy()
            assert np.isfinite(normalized).all() and np.isfinite(features).all()
            scores=self.scores.cpu().tolist() if self.scores is not None else None
            noise=self.noise.cpu().numpy()
            self.receipts={}
            for _,meta in outputs:
                i=meta['slot']
                m=self.ids[i]
                path=bc.slots(m)
                count=bc.budget(m)
                mask0=self.decoded[i] if self.decoded is not None else None
                trace=dict(mask=m,m=bc.full(m),steps_slots=path,depths=list(map(len,path)),
                    last_depth=len(path[1]),budget=count,logical_calls=count,batch_slots=self.batch_slots,
                    physical_calls=len(self.calls),scores=scores[i] if scores is not None else None,
                    price=self.price,decoder=self.mode,decoded=mask0,features_sha256=_sha(features[i]),
                    noise_sha256=_sha(noise[i]),normalized_sha256=_sha(normalized[i]))
                assert trace['noise_sha256']==NOISE[self.action_horizon]
                self.receipts[i]=trace
                meta.update(action_blocks=count,route=self.case,**trace)
            return outputs
        finally:
            self.active=None

class NativeStatic(Base):
    """Surrogate-free official path. D0 and D1 differ in loops only."""
    inputs=Dynamic.inputs
    @torch.inference_mode()
    def plan(self,args,events=None,details=None):
        assert events is None and self.native and self.loops in (2,4)
        images,state,ctx,mask,z=args
        self.calls=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            sample=dict(first_frame_latents=self.net.parent.encode_image(images),
                        context=ctx,context_mask=mask,proprio=self.state.forward(state)[:,None,:])
            context,cm,keys,values,att=self.net.prefill(sample)
            cond=self.net.conditioning(self.net.student_action,context,cm)
            times,deltas=self.net.parent.infer_action_scheduler.build_inference_schedule(
                    2,z.device,z.dtype,shift_override=1.)
            for j in (0,1):
                z0=z
                v=self.net.velocity(z,(times[j]/1000).expand(len(z)),cond,(keys,values,att),
                                    loops=self.loops,d=.5,native_timestep=times[j].expand(len(z)))
                z=z+v*deltas[j]
                if details is not None:details.append((times[j],deltas[j],z0,v,z))
                if self.trace_calls:self.calls.extend((s,bc.PHYS[s]) for s in self.batch_slots[j])
        self.last_normalized=z
        return self.action.backward(z)

def static(p,case):
    if p.native:
        assert case in ('Native60','Native36')
        q=NativeStatic.__new__(NativeStatic)
        q.__dict__=vars(p).copy()
        q.loops=4 if case=='Native60' else 2
        q.batch_slots=[list(range(3))+list(range(27-6*q.loops,30)) for _ in range(2)]
    else:
        q=Static.__new__(Static)
        q.__dict__=vars(p).copy()
        q.set_route(case)
        q.batch_slots=q.spec['steps_slots']
    q.case=q.route=case
    q.router=q.force=q.active=None
    return q

def profiles(p):
    """Same frozen policy and preprocessing per base for synchronized B1 timing."""
    assert p.router is not None and p.force is None and p.active is None
    q=copy(p)
    if p.native:
        q.switch('Native-Transfer',p.router,p.price)
        return {q.case:q,**{case:static(p,case) for case in ('Native60','Native36')}}
    from dynamic17 import Dynamic as R17
    from model16 import load_router
    legacy=D.parent/'R17/weights/router.pt'
    assert digest(legacy)=='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
    r=R17.__new__(R17)
    r.__dict__=vars(p).copy()
    r.case=r.route='R17'
    r.router=load_router(legacy,p.device)
    r.host={n:torch.empty(n,dtype=torch.long,pin_memory=True) for n in (1,4)}
    r.collection=False
    r.collect=True
    q.switch('Adaptive',p.router,p.price)
    f=copy(q).switch('Fixed42',p.router,p.price)
    return {q.case:q,f.case:f,r.case:r,**{case:static(p,case) for case in ('BS2-42','F60')}}
