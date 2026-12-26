"""R18C-N5-90. R17 heads, one five-step solve. Dynamic slots are 9..14 only."""
from time import perf_counter_ns
import numpy as np
from evalproto import N5
from dynamic16 import Base,PRELUDE,prefill,pool,elastic,as_np,raw_sha,BITS
from pathlib import Path
import torch

import dynamic16, dynamic17
from dynamic17 import PATHS, LOGICAL, PHYS, WEIGHT, SHA, D
from common import digest

R17 = D.parent / 'R17'
R17_PACKAGE = R17 / 'weights/router.pt'
ROUTER_SHA = '2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
MASK_123 = PATHS.index((1, 2, 3))
assert PATHS[0] == () and MASK_123 == 1



def bind(path):
    return (path,tuple(tuple((s,PHYS[s]) for s in row[(0 if j else 3):]) for j,row in enumerate(path)))
PLANS=[bind(x) for x in N5]
# Precompute all legal pairs of unions for a fixed four-slot batch.
UNIONS={}
for a in range(64):
    for b in range(64):
        if (a|b)!=63:continue
        path=list(N5[0])
        path[2]=[0,1,2]+[9+k for k in range(6) if a>>k&1]+list(range(21,30))
        path[3]=[0,1,2]+[9+k for k in range(6) if b>>k&1]+list(range(15,30))
        UNIONS[a,b]=bind(path)
def dispatch(ids,active,row_masks):
    if len(ids)==1:
        assert active==[0] and 0<=ids[0]<=20
        return (*PLANS[ids[0]],{})
    assert len(ids)==4 and active and sorted(set(active))==active
    a=b=live=0
    choices=[]
    for i in active:
        assert 0<=i<4 and 0<=ids[i]<=20
        bits=BITS[ids[i]]
        a|=bits;b|=63^bits;live|=1<<i
        choices.append((1<<i,bits))
    if live==15 and a&b==0:return (*PLANS[ids[active[0]]],{})
    masks={}
    for k in range(6):
        selected=sum(row for row,bits in choices if bits>>k&1)
        for j,rows in enumerate((selected,live^selected),2):
            if rows not in (0,15):masks[j,9+k]=row_masks[rows]
    return (*UNIONS[a,b],masks)

class Dynamic(dynamic17.Dynamic):
    def __init__(self, package):
        package = Path(package).resolve()
        assert package == D / 'weights/router.pt'
        assert digest(package) == ROUTER_SHA == digest(R17_PACKAGE)
        # R17's constructor only admits R16/R17 paths. Use its identical F5+Router
        # initializer, requiring the exact R17 byte stream also before FREEZE.
        dynamic16.Dynamic.__init__(self, package)
        self.case = self.route = 'R18C-N5-90'
        self.n = 5
        self.collection = False
        self.collect = True
        self._telemetry = None

    @torch.inference_mode()
    def plan(self,args,events=None,details=None):
        assert events is None
        timer=self.timer
        frame=prefill(self,args,timer)
        z=frame.z
        n=len(z)
        active=list(range(n)) if self.active is None else self.active
        bits=self.host[n]
        self.noise=z
        self._telemetry=None
        self.features=None
        if self.force is None or self.collect:
            self.features=pool(frame)
            if timer:timer.mark('pool')
            ids=self.heads(timer)
        if self.force is None:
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
            times,deltas=self.net.parent.infer_action_scheduler.build_inference_schedule(5,z.device,z.dtype,shift_override=1.)
            if timer:timer.mark('scheduler')
            for j in range(5):
                if timer:timer.newstep(j)
                z0=z
                tau=(times[j]/1000).expand(n)
                native=times[j].expand(n)
                t=expert.time_embedding(elastic.sinusoidal_embedding_1d(expert.freq_dim,native))
                tmod=expert.time_projection(t).unflatten(1,(6,expert.hidden_dim))
                tmod=tmod+self.net.step_condition(tau.new_full(tau.shape,.2))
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
        assert (self.force is None or self.collection) and self.timer is None and self.trace_calls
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
                path=N5[self.ids[i]]
                trace=dict(U=list(PATHS[self.ids[i]]),steps_slots=path,last_depth=len(path[-1]),
                           logical_calls=90,batch_slots=self.batch_slots,physical_calls=len(self.calls))
                if self.features is not None:
                    rec=self.routing(i)
                    del rec['h']
                    rec['accepted']=rec['gate']>0
                    if self.force is None:
                        assert self.ids[i]==(rec['proposal'] if rec['accepted'] else 0)
                    trace.update(rec)
                self.receipts[i]=trace
                meta.update(action_blocks=90,route=self.case,normalized_sha256=raw_sha(normalized[i]),**trace)
            return outputs
        finally:
            self.active=None


def with_r17(p):
    """Original, unmodified heads, solver and dispatch on the same immutable F5."""
    q = dynamic17.Dynamic.__new__(dynamic17.Dynamic)
    q.__dict__ = p.__dict__.copy()
    q.case = q.route = 'R17'
    q.n = 2
    q.active = q.force = q.timer = None
    return q


def certify(*args):
    from check18 import certify as run
    return run(*args)
