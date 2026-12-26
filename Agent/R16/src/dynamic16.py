"""R16 shared B1/B4 executor. All path-dependent work waits for one path-id copy."""
from pathlib import Path
from time import perf_counter_ns
import copy
import numpy as np
import torch
from loopedwam.models import elastic
from paths14b import Resident as Static, WEIGHT, SHA
from inference import Resident as Base
from router import load_router as load15
from model16 import load_router
from evalproto import LOGICAL,PHYS,PATHS,D,raw_sha
from labels_features import pool,static_f5
from step0c import as_np

R15=D.parent/'R15'
R15_PACKAGE=R15/'weights/router.pt'

# For B4 the union of legal core slots can be any subset. Encode on the host
# and bind each resulting slot to its immutable K/V index and physical block.
BITS=tuple(sum(1<<(b-1) for b in u) for u in PATHS)
def path(j,bits):
    slots=[0,1,2]+[k+3 for k in range(6) if bits>>k&1]+list(range(9 if j else 21,30))
    return slots,[(s,PHYS[s]) for s in slots[(0 if j else 3):]]
STEPS=[[path(j,bits) for bits in range(64)] for j in (0,1)]
PRELUDE=((0,0),(1,1),(2,2))
def plan(a,b):
    first,first_tail=STEPS[0][a]
    second,second_all=STEPS[1][b]
    return [first,second],(first_tail,second_all)
PLANS=[plan(bits,63^bits) for bits in BITS]
assert [x[0] for x in PLANS]==LOGICAL

def dispatch(ids,active,row_masks):
    if len(ids)==1:
        assert active==[0] and 0<=ids[0]<=20
        return (*PLANS[ids[0]],{})
    assert len(ids)==4 and active and sorted(set(active))==active
    either,second=0,0
    live=0
    choices=[]
    for i in active:
        assert 0<=i<4 and 0<=ids[i]<=20
        bits=BITS[ids[i]]
        choices.append((1<<i,bits))
        either|=bits
        second|=63^bits
        live|=1<<i
    if live==15 and (either&second)==0:
        return (*PLANS[ids[active[0]]],{})
    masks={}
    for k in range(6):
        selected=sum(row for row,bits in choices if bits>>k&1)
        for j,rows in enumerate((selected,live^selected)):
            if rows not in (0,15):
                masks[j,k+3]=row_masks[rows]
    return (*plan(either,second),masks)


def prefill(p,args,timer=None):
    """Reuse R15's tapped video and exact pool. Defer action K/V until path IDs are queued."""
    images,state,ctx,mask,z=args
    assert images.shape==(len(z),3,224,448) and state.shape==(len(z),8) and z.shape==(len(state),8,7)
    parent=p.net.parent
    with torch.autocast('cuda',dtype=torch.bfloat16):
        latents=parent.encode_image(images)
        if timer:timer.mark('vae')
        proprio=p.state.forward(state)
        if timer:timer.mark('state_minmax')
        context,cm=parent._append_proprio_to_context(ctx,mask,proprio)
        if timer:timer.mark('proprio')
        video=parent.video_expert.prepare(x=latents,timestep=latents.new_zeros(len(z)),context=context,
                    context_mask=cm,action=None,fuse_vae_embedding_in_latents=True)
        if timer:timer.mark('vision_prepare')
        length=video[0].shape[1]
        att=parent._build_mot_attention_mask(length,8,video[9],latents.device)
        if timer:timer.mark('attention_mask')
        taps=dict(text=ctx,text_mask=mask,proprio=proprio)
        keys,values=static_f5._video_with_taps(parent.mot,video,att[:length,:length],taps)
        if timer:timer.mark('vision_prefill')
    assert len(keys)==len(values)==30
    return static_f5.Frame(z,(context,cm),(keys,values,att[length:,:]),taps)


def heads(router,x,legacy,timer):
    with torch.autocast('cuda',enabled=False):
        if legacy:
            ids=router(x)
            if timer:timer.mark('normalize_mlp_select')
        else:
            z=router.normalize(x)
            if timer:timer.mark('normalize')
            u,first,gap=router.propose(z)
            if timer:timer.mark('selector')
            ids=router.decide(u,router.accept(z,u,first,gap))
            if timer:timer.mark('gate')
    return ids


class Dynamic(Static):
    def __init__(self,package,legacy=False):
        super().__init__(case='R15' if legacy else 'R16',route='P42')
        self.legacy=legacy
        self.router=(load15 if legacy else load_router)(package,self.device)
        self.route=self.case
        self.k=4
        self.active=self.timer=self.force=None
        self.trace_calls=True
        self.receipts={}
        # Fixed constant lookup. No image, feature, proposal or K/V is reused.
        self.row_masks=torch.tensor([[bool(m>>i&1) for i in range(4)] for m in range(16)],
                                  device=self.device,dtype=torch.bool).reshape(16,4,1,1).unbind()
        self.host={n:torch.empty(n,dtype=torch.long,pin_memory=True) for n in (1,4)}
        self.ready=torch.cuda.Event()
        assert list(PHYS)==[i for _,i in self.net.student.virtual_schedule()]

    @torch.inference_mode()
    def plan(self,args,events=None,details=None):
        assert events is None
        timer=self.timer
        frame=prefill(self,args,timer)
        z=frame.z
        n=len(z)
        active=list(range(n)) if self.active is None else self.active
        bits=self.host[n]
        self.features=pool(frame)
        if timer:timer.mark('pool')
        if self.force is None:
            ids=heads(self.router,self.features,self.legacy,timer)
            bits.copy_(ids,non_blocking=True)
            self.ready.record()
        if timer:timer.mark('path_copy')
        self.calls=[]
        mot=self.net.student
        expert=self.net.student_action
        context,cm=frame.cond
        with torch.autocast('cuda',dtype=torch.bfloat16):
            # Same stream. The decision precedes any denoising. Defer the CPU
            # wait while issuing the action conditioning and fixed prelude.
            emb=expert.text_embedding(context)
            mask=cm[:,None,:].expand(-1,8,-1)
            text_kv=elastic.cache_text_kv(expert,emb)
            if timer:timer.mark('action_context')
            times,deltas=self.net.parent.infer_action_scheduler.build_inference_schedule(2,z.device,z.dtype,shift_override=1.)
            if timer:timer.mark('scheduler')
            for j in (0,1):
                if timer:timer.newstep(j)
                z0=z
                tau=(times[j]/1000).expand(n)
                native=times[j].expand(n)
                t=expert.time_embedding(elastic.sinusoidal_embedding_1d(expert.freq_dim,native))
                tmod=expert.time_projection(t).unflatten(1,(6,expert.hidden_dim))
                tmod=tmod+self.net.step_condition(tau.new_full(tau.shape,.5))
                if timer:timer.stepmark('time_step_condition')
                x=expert.action_encoder(z)
                if timer:timer.stepmark('input_projection')
                freqs=expert.get_freqs(z.shape[1])
                if timer:timer.stepmark('indices')
                if j==0:
                    for slot,index in PRELUDE:
                        x=elastic._block(mot,index,slot,x,freqs,tmod,mask,*frame.cache,text_kv)
                        if self.trace_calls:self.calls.append((slot,index))
                    if timer:
                        timer.stepmark('prelude')
                        t0=perf_counter_ns()
                    if self.force is None:
                        self.ready.synchronize()
                        self.ids=bits.tolist()
                    else:
                        self.ids=list(self.force)
                    if timer:
                        t1=perf_counter_ns()
                        timer.host('path_host_wait',t0,t1)
                    self.batch_slots,steps,masks=dispatch(self.ids,active,self.row_masks)
                    if timer:
                        timer.host('path_dispatch',t1,perf_counter_ns())
                        timer.mark('dispatch')
                for slot,index in steps[j]:
                    if timer:timer.visit(slot)
                    use=masks.get((j,slot))
                    source=x if use is None else torch.where(use,x,0.)
                    y=elastic._block(mot,index,slot,source,freqs,tmod,mask,*frame.cache,text_kv)
                    x=y if use is None else torch.where(use,y,x)
                    if self.trace_calls:self.calls.append((slot,index))
                if timer:timer.stepmark(timer.group)
                v=expert.post(x)
                if timer:timer.stepmark('output_projection')
                z=z+v*deltas[j]
                if timer:timer.stepmark('update')
                if details is not None:details.append((times[j],deltas[j],z0,v,z))
        self.last_normalized=z
        physical=self.action.backward(z)
        if timer:timer.mark('inverse_minmax')
        return physical

    @torch.inference_mode()
    def predict_many(self,inputs,keys):
        assert self.force is None and self.timer is None and self.trace_calls and not self.legacy
        self.active=sorted(self.slots[k] for k in keys)
        try:
            outputs=Base.predict_many(self,inputs,keys)
            assert self.calls==[(s,PHYS[s]) for s in sum(self.batch_slots,[])]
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
                meta.update(action_blocks=42,route='R16',normalized_sha256=raw_sha(normalized[i]),**trace)
            return outputs
        finally:
            self.active=None


def with_r15(p,optimized):
    """Share exactly the same F5 and input stack, swap only the R15 routing head."""
    import dynamic15
    q=(Dynamic if optimized else dynamic15.Dynamic).__new__(Dynamic if optimized else dynamic15.Dynamic)
    q.__dict__=p.__dict__.copy()
    q.legacy=True
    q.case=q.route='R15'
    q.router=load15(R15_PACKAGE,p.device)
    return q


def certify(*args):
    from check16 import certify as run
    return run(*args)
