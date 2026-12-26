"""Official restart sequence in a clean simulator process, no actions or policy."""
import os,runpy,sys,hashlib,collections,time,json
from pathlib import Path
runpy.run_path(str(Path(os.environ['OUT'])/'src/bridge.py'))
import gr1_sim as gs, numpy as np
import ledger as L
from collections import Counter
class Halt(BaseException):pass
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
original=gs._frame_evidence
cell,trial,number=map(int,sys.argv[1:4])
save=Path(os.environ['D'])/'checks/scene_audit'
name=L.logid(cell,trial)
ref=L.load(Path(os.environ['R13_FULL_SCENES'])/(name+'.json'))
def capture(env,obs):
    old=original(env,obs)
    rgb=env.render_cache.copy()
    ctx=env.env.sim._render_context_offscreen
    con,scn=ctx.con,ctx.scn
    from OpenGL import GL as g
    import mujoco as mj
    import cv2
    print('INITIAL',name,os.environ["R13_GPU"],gs.TASKS[cell],digest(rgb),old['latest_rgb']['sha256'],'ref_match',old==ref['frame_evidence'],flush=True)
    print('GL',mj.__version__,g.glGetString(g.GL_VERSION),con.offSamples,scn.flags)
    viewport=mj.MjrRect(0,0,1280,800)
    def render():
        mj.mjr_render(viewport,scn,con)
        return ctx.read_pixels(1280,800)[::-1].copy()
    def policy(a):
        s=cv2.resize(a[310:770,110:1130], (720,480),cv2.INTER_AREA)
        return cv2.resize(np.pad(s,((120,120),(0,0),(0,0))), (256,256),cv2.INTER_AREA)
    def sample(tag,n):
        counter=Counter()
        for j in range(n+1):
            a=rgb if not j else render()
            h=digest(a)
            if not counter[h]:
                b=policy(a)
                y,x=np.where(np.any(a!=rgb,axis=2))
                print('sample',tag,j,h,digest(b),'pixels',len(x),np.count_nonzero(b!=policy(rgb)),list(zip(y[:5].tolist(),x[:5].tolist())),flush=True)
                if len(counter)<10:
                    dest=save/(name+'-'+h+'.npy')
                    if not dest.exists():np.save(dest,a)
            counter[h]+=1
        print('frequencies',tag,dict(counter),flush=True)
    sample('frozen',number)
    if len(sys.argv)>4:exec(compile(Path(sys.argv[4]).read_bytes(),sys.argv[4],'exec'),dict(globals(),**locals()))
    return old
def plan(i,obs,text,info):
    print('META',[(k,info[k]==ref[k]) for k in info],str(text)==ref['instruction'],flush=True)
    raise Halt
gs._frame_evidence=capture
try:gs.run(gs.TASKS[cell],trial+1,plan,None,start=trial)
except Halt:pass
