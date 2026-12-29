"""One original prefill, one R17 decision, a pair of linear heads, one selected solve."""
import torch, numpy as np
from time import perf_counter_ns
from evalproto import D,PHYS,PATHS,digest,raw_sha
from paths21 import LOGICAL21,dispatch
from dynamic17 import Dynamic as Frozen,Base,as_np,prefill,pool,PRELUDE,elastic
import dynamic16
from budget21 import Budget,PARENT

OLD=D.parent/'R17/weights/router.pt'
class Dynamic(Frozen):
    def __init__(self,case='collect'):
        assert digest(OLD)==PARENT
        dynamic16.Dynamic.__init__(self,OLD)
        self.case=self.route=case
        self.collection=case=='collect'
        self.budget=None if self.collection else Budget(D/'weights/router.pt',self.device)
        self.override=self._telemetry=None
        self.collect=True
        self.host={n:torch.empty((n,3),dtype=torch.long,pin_memory=True) for n in (1,4)}

    def heads(self,timer):
        ids=super().heads(timer)
        if self.budget is not None:
            self.q39,self.q42,self.q45,tier=self.budget.score(self.h,self.gate)
            if timer:timer.mark('budget')
        else:tier=torch.full_like(ids,42)
        return torch.stack((self.proposal,ids,tier),dim=1)

    def choose(self,buf):
        values=buf.tolist()
        self.adaptive=[x[2] for x in values]
        assert all(t in (39,42,45) for t in self.adaptive),'nonfinite score'
        self.tiers=self.adaptive if self.override is None else list(self.override)
        assert len(self.tiers)==len(values) and all(t in (39,42,45) for t in self.tiers)
        return [s if t==42 else u+(20 if t==39 else 40) for (u,s,_),t in zip(values,self.tiers,strict=True)]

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
                        self.ids=self.choose(bits)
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
        assert self.timer is None and self.trace_calls
        self.active=sorted(self.slots[k] if k in self.slots else self.slots[k[:2]] for k in keys)
        if not self.collection:
            assert self.force is None and self.collect
            assert (self.case=='Shuffle')==(self.override is not None)
        try:
            outputs=Base.predict_many(self,inputs,keys)
            assert self.calls==[(s,PHYS[s]) for s in sum(self.batch_slots,[])] and 39<=len(self.calls)<=48
            normalized=as_np(self.last_normalized)
            assert normalized.shape==(4,8,7) and normalized.dtype==np.float32 and np.isfinite(normalized).all()
            if not self.collection:
                qs=as_np(torch.stack([self.q39,self.q42,self.q45],1)).tolist()
            self.receipts={}
            for _,meta in outputs:
                i=meta['slot'];idx=self.ids[i];path=LOGICAL21[idx]
                count=sum(map(len,path))
                trace=dict(id=idx,steps_slots=path,last_depth=len(path[1]),budget=count,logical_calls=count,
                    batch_slots=self.batch_slots,physical_calls=len(self.calls))
                if not self.collection:
                    rec=self.routing(i);del rec['h']
                    u=rec['proposal'];accepted=rec['gate']>0
                    assert count==self.tiers[i] and idx==({39:u+20,45:u+40,42:u if accepted else 0}[count])
                    trace.update(rec,U=list(PATHS[u]),accepted=accepted,adaptive=self.adaptive[i],
                                 q39=qs[i][0],q42=qs[i][1],q45=qs[i][2])
                self.receipts[i]=trace
                meta.update(action_blocks=count,route=self.case,normalized_sha256=raw_sha(normalized[i]),**trace)
            return outputs
        finally:self.active=None

def certify(*args):
    from check21 import certify as run
    return run(*args)
