"""Use only previous raw translation deltas at matching execution times."""
import time
import numpy as np
def align(policy,server,pl):
    original=server._record
    e=server.chunk_size
    assert 3<=e<=29 and e==pl['E']
    def record(obs,trace,raw,telemetry):
        prev=trace[-1] if trace else None
        result=original(obs,trace,raw,telemetry)
        t0=time.perf_counter_ns()
        current=trace[-1]
        cmd=result['actions']
        k=obs['physical_step']
        assert (prev is None)==(k==0)
        changed=conflict=False
        before=after=None
        avg=0.
        if prev is not None:
            assert k-prev['physical_step']==e
            old=np.asarray(prev['overlap_tail'],dtype=cmd.dtype)
            end=np.asarray(prev['overlap_end'],dtype=cmd.dtype)
            xyz=cmd[:3,:3].copy()
            before=float(np.linalg.norm(xyz[0]-end))
            conflict=not np.array_equal(old[:,3],cmd[:3,6])
            if not conflict:
                w=np.array([1/2,1/3,1/6],dtype=cmd.dtype)[:,None]
                cmd[:3,:3]=xyz+w*(old[:,:3]-xyz)
                avg=float(np.linalg.norm(cmd[:3,:3]-xyz,axis=1).mean())
                changed=True
            after=float(np.linalg.norm(cmd[0,:3]-end))
        current.update(overlap_changed=changed,overlap_conflict=conflict,overlap_before=before,
                overlap_after=after,overlap_xyz_change=avg,overlap_end=cmd[e-1,:3].tolist(),
                overlap_tail=cmd[e:e+3][:,[0,1,2,6]].tolist())
        current['overlap_ms']=(time.perf_counter_ns()-t0)/1e6
        return result
    server._record=record

import math
from contextvars import ContextVar

def diameter(trace, xyz):
    if len(trace)<6:return None
    # Exclude the initial state, for parity with post-step XYZ from the audit.
    pts=[p['eef_xyz'] for p in trace[-5:]]+[xyz]
    return max(math.dist(a,b) for i,a in enumerate(pts) for b in pts[:i])

def install(policy,server,pl):
    from loopskip.wam import batched
    import torch
    assert policy.fixed_noise and policy.seed==42 and pl['E']==10
    align(policy,server,pl)
    predict, modes, denoise=server.predict_batch, batched.video_modes, batched.denoise
    current=ContextVar('escape')
    def wrap(obs_batch,ctx_batch):
        aux=[]
        for obs,ctx in zip(obs_batch,ctx_batch,strict=True):
            t=time.perf_counter_ns()
            hist=server.traces[server.sessions[ctx.session_id]]
            xyz=[float(x) for x in obs['states'][:3]]
            d=diameter(hist,xyz)
            aux.append(dict(eef_xyz=xyz,diameter=d,escape=d is not None and d<.03,
                            detect_ms=(time.perf_counter_ns()-t)/1e6))
        token=current.set((aux,{}))
        try:return predict(obs_batch,ctx_batch)
        finally:current.reset(token)

    def gated(p,*args,**kwargs):
        labels,used=modes(p,*args,**kwargs)
        aux,order=current.get()
        assert p is policy and len(labels)==len(aux)
        order.update(batched.groups(labels))
        return labels,used
    def run(p,sample,contact,z,mode):
        aux,order=current.get()
        ids=order.pop(mode)
        assert len(ids)==len(z)
        flags=[aux[i]['escape'] for i in ids]
        if any(flags):
            z=z*torch.tensor([-1.0 if f else 1.0 for f in flags],device=z.device,dtype=z.dtype)[:,None,None]
        for i in ids:aux[i]['checked_mode']=mode
        return denoise(p,sample,contact,z,mode)
    record=server._record
    def save(obs,trace,raw,telemetry):
        aux,order=current.get()
        assert not order
        data=aux.pop(0)
        assert data['checked_mode']==telemetry['video_mode']
        assert data['eef_xyz']==[float(x) for x in obs['states'][:3]]
        telemetry.update(data)
        return record(obs,trace,raw,telemetry)
    server.predict_batch=wrap
    batched.video_modes=gated
    batched.denoise=run
    server._record=save
