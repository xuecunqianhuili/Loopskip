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

from contextvars import ContextVar
def install(policy,server,pl):
    import torch
    from loopskip.wam import batched
    n=policy.steps
    assert n==pl['N']==5
    align(policy,server,pl)
    original=server.predict_batch
    video=batched.video_modes
    select=policy.router.select_gear
    save=server._record
    current=ContextVar('routing_context')
    def predict(obs_batch,ctx_batch):
        rows=[]
        for ctx in ctx_batch:
            trace=server.traces[server.sessions[ctx.session_id]]
            rows.append(dict(hint=trace[-1]['joint_last'] if trace else -1,proposed=[]))
        token=current.set((rows,{}))
        try:
            out=original(obs_batch,ctx_batch)
            assert not rows
            return out
        finally:current.reset(token)
    def gated(*a,**kw):
        labels,used=video(*a,**kw)
        rows,groups=current.get()
        for mode,ix in batched.groups(labels):
            assert mode not in groups
            groups[mode]=[rows[i] for i in ix]
        return labels,used
    def choose(features,tau,**kw):
        proposed=select(features,tau,**kw)
        fast=kw['restrict_fast_video']
        mode='fast12' if fast else 'full30'
        part=current.get()[1][mode]
        result=[]
        # Original dispatch immediately converts selected indices to a list.
        for r,g in zip(part,proposed.tolist(),strict=True):
            r['proposed'].append(g)
            assert 0<=g<=(3 if fast else 6)
            if r['hint']==-1:gear=g
            else:gear=min(3 if fast else 6,max(r['hint'],r['proposed'][0]))
            result.append(gear)
        return proposed.new_tensor(result)
    def record(obs,trace,raw,telemetry):
        r=current.get()[0].pop(0)
        g=r['proposed']
        assert len(g)==n
        gears=telemetry['action_gears']
        if trace:
            assert r['hint']==trace[-1]['joint_last']
            cap=3 if telemetry['video_depth']==12 else 6
            assert gears==[min(cap,max(r['hint'],g[0]))]*n
        else:assert r['hint']==-1 and gears==g
        telemetry.update(r,joint_last=g[-1],different=sum(a!=b for a,b in zip(gears,g)))
        return save(obs,trace,raw,telemetry)
    policy.router.select_gear=choose
    server.predict_batch=predict
    batched.video_modes=gated
    server._record=record
