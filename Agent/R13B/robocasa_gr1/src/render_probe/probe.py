import os,runpy,sys,hashlib,collections,time
from pathlib import Path
runpy.run_path(str(Path(os.environ['OUT'])/'src/bridge.py'))
import gr1_sim as sim, numpy as np
class Halt(BaseException):pass
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()[:14]
original=sim._frame_evidence
def capture(env,obs):
    old=original(env,obs)
    raw=env.env
    sim=raw.sim
    ctx=sim._render_context_offscreen
    con=ctx.con
    scn=ctx.scn
    from OpenGL import GL as g
    import mujoco as mj
    scene=env.render_cache.copy()
    print('raw',digest(scene),digest(scene[310:770,110:1130]),scene[7,1162])
    print(mj.__version__,g.glGetString(g.GL_VERSION),con.offSamples,scn.flags)
    viewport=mj.MjrRect(0,0,1280,800)
    def render():
        mj.mjr_render(viewport,scn,con)
        return ctx.read_pixels(1280,800)[::-1]
    def sample(tag,n=55):
        imgs={}
        counts=collections.Counter()
        begin=time.monotonic()
        for j in range(n):
            a=render()
            h=digest(a)
            if h not in imgs:
                y,x=np.where(np.any(scene!=a,axis=-1))
                imgs[h]=(digest(a[310:770,110:1130]),len(x),list(zip(y[:2].tolist(),x[:2].tolist())),a[7,1162].tolist())
            counts[h]+=1
        print(tag,round(time.monotonic()-begin,2),dict(counts),str(imgs)[:330])
    sample('orig')
    target=g.GL_TEXTURE_2D
    textures=[]
    for i in range(con.ntexture):
        tid=con.texture[i]
        kind=con.textureType[i]
        if kind!=0:continue
        g.glBindTexture(target,tid)
        def val(t):return float(g.glGetTexParameterfv(target,t))
        textures.append((i,int(tid),val(0x84fe),val(g.GL_TEXTURE_MIN_FILTER),val(g.GL_TEXTURE_MAG_FILTER)))
    print('tex',con.ntexture,len(textures),textures[:4], 'state',g.glGetIntegerv(g.GL_ACTIVE_TEXTURE))
    if len(sys.argv)>1:
        exec(compile(Path(sys.argv[1]).read_bytes(),sys.argv[1],'exec'),dict(globals(),**locals()))
    raise Halt
sim._frame_evidence=capture
try:sim.run(sim.TASKS[1],1,None,None)
except Halt:pass
