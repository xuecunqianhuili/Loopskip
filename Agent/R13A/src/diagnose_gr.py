"""Isolate same-state EGL renders without policy or controls."""
import gr1_sim as sim, numpy as np,sys,os,time,hashlib,json
from pathlib import Path
from resources import gpus
d=gpus()[2]
assert d['free_MiB']>4600 and not d['protected']
class Halt(BaseException):pass
root=sim.OUT/'checks/render'/str(time.time_ns())
root.mkdir(parents=True)
def capture(env,obs):
    ev=old(env,obs)
    raw=env.env
    a=env.render_cache
    print('ID',root,ev['ego_upright'],flush=True)
    frames=[a]
    for j in range(3):
        frames.append(np.ascontiguousarray(raw.sim.render(width=1280,height=800,camera_name='egoview')[::-1]))
    if os.getenv("RUN_GL"):
        from OpenGL import GL
        from collections import Counter
        def digest(arr):return hashlib.sha256(arr.tobytes()).hexdigest()[:12]
        print('GL dither',GL.glIsEnabled(GL.GL_DITHER),'samples',GL.glGetIntegerv(GL.GL_SAMPLES))
        ctx=raw.sim._render_context_offscreen
        print('flags',ctx.scn.flags,ctx.con.offSamples)
        print('mv',[(k,getattr(ctx.con,k)) for k in ('offWidth','offHeight','offFBO','offFBO_r')])
        scn=ctx.scn
        import mujoco
        for mode in ['reread','redraw','flush','strict','mjr','nice','fast','no_texture']:
            old_flags=scn.flags.copy()
            if mode in ('nice','fast'):
                for hint in [GL.GL_PERSPECTIVE_CORRECTION_HINT,GL.GL_FRAGMENT_SHADER_DERIVATIVE_HINT]:GL.glHint(hint, GL.GL_NICEST if mode=='nice' else GL.GL_FASTEST)
            if mode=="no_shadows":scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
            if mode=="no_reflect":scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=0
            if mode=="no_sky":scn.flags[mujoco.mjtRndFlag.mjRND_SKYBOX]=0
            if mode=="no_texture":
                for g in scn.geoms[:scn.ngeom]:g.matid=-1
            hashes=Counter()
            crops=Counter()
            for i in range(45):
                if mode in ('redraw','nice','fast') or mode.startswith("no_") or mode in ("mjr","flush","strict"):
                    if mode=="strict": GL.glFinish()
                    mujoco.mjr_render(viewport=mujoco.MjrRect(0,0,1280,800),scn=scn,con=ctx.con)
                    if mode=="flush":GL.glFlush()
                    if mode in ("strict","mjr"):mujoco.mjr_finish()
                b=ctx.read_pixels(1280,800)[::-1]
                hashes[digest(b)]+=1
                crops[digest(b[310:770,110:1130])]+=1
            print('GL TEST',mode,hashes,crops,flush=True)
            scn.flags[:]=old_flags
    m=raw.sim.model._model
    info={}
    for k in dir(m):
        if k.startswith('_'):continue
        v=getattr(m,k)
        if isinstance(v,np.ndarray) and v.dtype.kind in 'fiu' and v.size:
            info[k]=hashlib.sha256(v.tobytes()).hexdigest()
    info.update(frames=[hashlib.sha256(x.tobytes()).hexdigest() for x in frames])
    np.save(root/'frames.npy',frames)
    (root/'model.json').write_text(json.dumps(info))
    print('RENDER',info['frames'])
    return ev
old=sim._frame_evidence
sim._frame_evidence=capture
def end(i,obs,text,meta):
    (root/'meta.json').write_text(json.dumps(meta))
    raise Halt()
try:sim.run(sim.TASKS[1],1,end,None)
except Halt:pass
