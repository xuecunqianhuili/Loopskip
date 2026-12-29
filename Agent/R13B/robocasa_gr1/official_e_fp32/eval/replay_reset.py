"""Cold check of the original failing scene. Invoked only in a disposable simulator.
The initial frame and all fixed-pose re-renders must be identical. No policy is called.
"""
import os,sys,runpy,hashlib
from pathlib import Path
base=Path(os.environ['OUT'])
runpy.run_path(str(base/'src/bridge.py'))
import gr1_sim as sim, ledger as L
import numpy as np
import mujoco as mj
class Captured(BaseException):
    pass

source=sim._frame_evidence
def frame(env,obs):
    report=source(env,obs)
    ctx=env.env.sim._render_context_offscreen
    if ctx._msaa_fp32!=((1280,800),4):raise ValueError('unexpected render target')
    rect=mj.MjrRect(0,0,1280,800)
    for i in range(96):
        mj.mjr_render(rect,ctx.scn,ctx.con)
        image=ctx.read_pixels(1280,800)[::-1]
        if hashlib.sha256(image.tobytes()).hexdigest()!=report['ego_upright']['sha256']:
            raise ValueError('render replay mismatch at 003-001 draw '+str(i+1))
    return report
def take(idx,obs,text,info):
    if idx!=1:raise ValueError('reset sequence')
    fields={}
    for k,v in obs.items():
        a=np.asarray(v)
        if a.dtype.kind=='O':raise ValueError('invalid dtype')
        fields[k]=[a.dtype.str,list(a.shape),hashlib.sha256(a.tobytes()).hexdigest()]
    scene=dict(info,instruction=str(text),fields=fields,initial_obs=L.digest(fields))
    L.seal(base/'checks/replay.json',dict(scene=scene,redraws=96,scored=False,trial='003-001'))
    print('fixed-reset byte-identical',idx,scene['initial_id'],info['frame_evidence']['latest_rgb']['sha256'],flush=True)
    raise Captured
sim._frame_evidence=frame
os.environ.pop('R13_RENDER_AUDIT',None)
try:sim.run(sim.TASKS[3],2,take,None,start=1)
except Captured:pass
else:raise ValueError('missing frozen scene')
