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

def install(policy,server,pl):
    from collections import deque
    import torch
    align(policy,server,pl)
    original=server._record
    select=policy.router.select_gear
    n=policy.steps
    assert n==pl['N']
    # One call per step per visual group; each complete group has exactly n calls.
    proposed={'full30':deque(),'fast12':deque()}
    rows=[]
    previous=None
    def choose(features,tau,**kw):
        nonlocal previous
        g=select(features,tau,**kw)
        mode='fast12' if kw['restrict_fast_video'] else 'full30'
        chosen=g if not rows else torch.maximum(g,previous)
        previous=chosen
        rows.append(g)
        if len(rows)==n:
            proposed[mode].extend(torch.stack(rows,dim=1).tolist())
            rows.clear()
            previous=None
        return chosen
    def record(obs,trace,raw,telemetry):
        assert not rows and previous is None
        orig=proposed[telemetry['video_mode']].popleft()
        gears=telemetry['action_gears']
        assert np.maximum.accumulate(orig).tolist()==gears
        telemetry.update(proposed=orig,held_steps=sum(x!=y for x,y in zip(orig,gears)))
        return original(obs,trace,raw,telemetry)
    policy.router.select_gear=choose
    server._record=record
