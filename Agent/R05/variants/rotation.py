"""Use only previous raw translation and rotation command deltas at matching execution times."""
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
        # Leave C's translation and gripper intact. The rotational channels are
        # local axis-angle increments, not absolute orientations.
        before_r=after_r=None
        if prev is not None:
            end=np.asarray(prev['rot_end'],dtype=cmd.dtype)
            before_r=float(np.linalg.norm(cmd[0,3:6]-end))
            if changed:
                tail=np.asarray(prev['rot_tail'],dtype=cmd.dtype)
                cmd[:3,3:6]+=w*(tail-cmd[:3,3:6])
            after_r=float(np.linalg.norm(cmd[0,3:6]-end))
        current.update(rot_before=before_r,rot_after=after_r,rot_end=cmd[e-1,3:6].tolist(),
                       rot_tail=cmd[e:e+3,3:6].tolist(),combined_ms=(time.perf_counter_ns()-t0)/1e6)
        return result
    server._record=record
