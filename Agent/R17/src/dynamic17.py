"""R17 uses R16's original F5, feature, path and two-step solver operations.

The collection-only override always specifies static IDs in the original slots.
The regular deployed path never sets force. Only the online Gate decides.
"""
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch
import dynamic16,model16
from dynamic16 import prefill,dispatch,PRELUDE,WEIGHT,SHA,PHYS,PATHS,LOGICAL,Base,elastic,D,raw_sha,pool,as_np
from common import digest,read

R16=D.parent/'R16'
R16_PACKAGE=R16/'weights/router.pt'


class Dynamic(dynamic16.Dynamic):
    def __init__(self,package):
        package=Path(package).resolve()
        assert package in (R16_PACKAGE,D/'weights/router.pt')
        self.collection=package==R16_PACKAGE
        assert digest(package)==read(package.parents[1]/'plans/deployment.json')['router_sha256']
        super().__init__(package)
        self.case=self.route='R16' if self.collection else 'R17'
        self.collect=True
        self._telemetry=None

    def heads(self,timer):
        r=self.router
        with torch.autocast('cuda',enabled=False):
            z=r.normalize(self.features)
            if timer:timer.mark('normalize')
            self.scores=model16.scores(r.selector(z),r.X,r.P)
            u,first,gap=model16.propose(self.scores)
            if timer:timer.mark('selector')
            inp=model16.gate_input(z,u,first,gap,r.X,r.mu,r.sd)
            h=r.gate[1](r.gate[0](inp))
            gate=r.gate[2](h)[:,0]
            ids=r.decide(u,gate)
            if timer:timer.mark('gate')
        self.proposal,self.score,self.gap,self.h,self.gate,self.decision=u,first,gap,h,gate,ids
        return ids

    def routing(self,i):
        # This is telemetry after the solve. Tensors were produced before denoising.
        if self._telemetry is None:
            assert self.features is not None
            stats=torch.stack((self.proposal.float(),self.score,self.gap,self.gate),dim=1)
            values=as_np(torch.cat((stats,self.h),dim=1))
            assert values.dtype==np.float32 and np.isfinite(values).all()
            self._telemetry=values.tolist()
        uid,score,gap,gate,*h=self._telemetry[i]
        assert 1<=uid<=20 and len(h)==64
        return dict(proposal=int(uid),score=score,gap=gap,gate=gate,h=h)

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
                path=LOGICAL[self.ids[i]]
                trace=dict(U=list(PATHS[self.ids[i]]),steps_slots=path,last_depth=len(path[1]),
                           logical_calls=42,batch_slots=self.batch_slots,physical_calls=len(self.calls))
                if self.features is not None:
                    rec=self.routing(i)
                    del rec['h']
                    rec['accepted']=rec['gate']>0
                    if self.force is None:
                        assert self.ids[i]==(rec['proposal'] if rec['accepted'] else 0)
                    trace.update(rec)
                self.receipts[i]=trace
                meta.update(action_blocks=42,route=self.case,normalized_sha256=raw_sha(normalized[i]),**trace)
            return outputs
        finally:
            self.active=None


def with_r16(p):
    """Reference implementation using the frozen R16 head and this same F5."""
    q=dynamic16.Dynamic.__new__(dynamic16.Dynamic)
    q.__dict__=p.__dict__.copy()
    q.case=q.route='R16'
    q.router=model16.load_router(R16_PACKAGE,p.device)
    q.active=q.force=q.timer=None
    return q


def certify(*args):
    from check17 import certify as run
    return run(*args)
