"""Use only previous raw translation deltas at matching execution times."""
import time
import numpy as np
def install(policy,server,pl):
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
        hold=False
        if prev is not None:
            # Test only actual past commands and all three prior tail outputs.
            end=prev['grip_end']
            hold=(end in (-1.,1.) and prev['late_switch'] and cmd[0,6]==-end
                  and bool(np.all(old[:,3]==end)))
            if hold:
                assert conflict and not changed
                cmd[:3,6]=end
                current['gripper_cmd']=float(cmd[0,6])
        current.update(hold=hold,grip_end=float(cmd[e-1,6]),
                       late_switch=bool(np.any(cmd[e-4:e-1,6]!=cmd[e-1,6])),
                       hold_ms=(time.perf_counter_ns()-t0)/1e6-current['overlap_ms'])
        return result
    server._record=record
