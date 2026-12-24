"""EGL repeatability for a fixed physical state."""
from common import *
from devices import rendering,env_for
import subprocess
import numpy as np
dest=OUT/'review/gl_repeat'
if len(sys.argv)>1:
    rendering()
    sys.path.insert(0,str(OUT/'review/ruler_v1/src'))
    from fullbench import ResumeBenchmark
    from adapter.eval_libero import camera_images
    from OpenGL import GL
    import mujoco
    t,i=map(int,sys.argv[1:])
    bench=ResumeBenchmark(suite=SUITES[-1],task_id=t,seed=42,prefix=8,max_steps=700,videos=0,video_root=str(dest),fast_render=True)
    info=bench.get_tasks()[0]
    obs=bench.reset(dict(info,episode_idx=0))
    model=bench._env.env.sim.model._model
    ctx=bench._env.env.sim._render_context_offscreen
    print('AA',model.vis.quality.offsamples,ctx.con.offSamples,'dither',GL.glIsEnabled(GL.GL_DITHER))
    saved={'initial':camera_images(obs)[1]}
    for key in ('mesh_normal','mesh_face','mesh_facenormal','body_pos','body_quat','geom_quat','site_rgba','mat_rgba','geom_rgba'):
        if hasattr(model,key): saved[key]=hashlib.sha256(getattr(model,key).tobytes()).hexdigest()
    def shoot(label):
        views=[]
        for j in range(12):
            mujoco.mjr_render(mujoco.MjrRect(0,0,256,256),ctx.scn,ctx.con)
            img=ctx.read_pixels(256,256)
            views.append(np.ascontiguousarray(img[::-1,::-1]))
        saved[label]=np.stack(views)
        print(i,label,'internal variation',np.count_nonzero(np.ptp(saved[label],axis=0)),'vs reset',np.count_nonzero(saved[label][0]!=saved['initial']))
    shoot('raw')
    reads=[ctx.read_pixels(256,256) for _ in range(12)]
    print('resolved',i,np.count_nonzero(np.ptp(np.stack(reads),axis=0)))
    GL.glEnable(GL.GL_SAMPLE_SHADING)
    GL.glMinSampleShading(1.0)
    shoot('per_sample')
    GL.glDisable(GL.GL_SAMPLE_SHADING)
    GL.glDisable(GL.GL_DITHER)
    shoot('dither_off')
    GL.glFinish()
    GL.glDisable(GL.GL_MULTISAMPLE)
    shoot('multisample_off')
    GL.glEnable(GL.GL_MULTISAMPLE)
    for samples in (0,2,8):
        model.vis.quality.offsamples=samples
        ctx.con.free()
        ctx.con=mujoco.MjrContext(model,mujoco.mjtFontScale.mjFONTSCALE_150)
        bench.egl.con=ctx.con
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN,ctx.con)
        shoot('samples_'+str(samples))
    np.savez(dest/f'{t}_{i}.npz',**saved)
    bench.cleanup()
else:
    dest.mkdir(exist_ok=True)
    t=2
    p=[subprocess.Popen([os.environ['EASY'],__file__,str(t),str(i)],env=dict(env_for([2]),PYTHONHASHSEED="42")) for i in range(3)]
    assert [q.wait() for q in p]==[0]*3
    a=np.load(dest/f'{t}_0.npz')
    for i in [1,2]:
        b=np.load(dest/f'{t}_{i}.npz')
        print('comparison',t,i,{k:int(np.sum(a[k]!=b[k])) for k in a if not np.array_equal(a[k],b[k])})
