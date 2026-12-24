"""Replay the recorded prefix to localize rendering differences with no model inference."""
import os, sys, subprocess,sqlite3
from common import *
from devices import rendering, env_for, occupancy
base=OUT/'review/ruler_v1'
dest=OUT/'review/render_fixed'
def worker(task,i):
    rendering()
    import numpy as np
    from fullbench import ResumeBenchmark
    from adapter.eval_libero import camera_images, observation_state
    bench=ResumeBenchmark(suite=SUITES[-1],task_id=task,seed=42,prefix=8,max_steps=700,videos=0,video_root=str(dest),fast_render=True)
    info=bench.get_tasks()[0]
    obs=bench.reset(dict(info,episode_idx=0))
    db=next((base/f'recordings/Ruler1/libero_10/task{task:02d}').glob('*.sqlite'))
    with sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True) as con:
        init,eid=con.execute('select metrics,eid from episode_results where episode_id=0').fetchone()
        actions=[json.loads(r[0])['action'] for r in con.execute('select fields from step_rows where eid=? order by step_id limit 72',(eid,))]
    assert bench.initial_hash==json.loads(init)['initial_state_sha256']
    saved={}
    def snapshot(j):
        a,b=camera_images(obs)
        saved[f'a{j}']=a.copy()
        saved[f'b{j}']=b.copy()
        saved[f's{j}']=observation_state(obs).copy()
    snapshot(0)
    if task==3:
        for j,cmd in enumerate(actions,1):
            bench.cameras.enable(j%8==0)
            obs=bench._env.step(cmd)[0]
            if j%8==0: snapshot(j)
    model=bench._env.env.sim.model._model
    for key in ('geom_rgba','geom_pos','body_pos','body_quat','site_rgba','mat_rgba'):
        if hasattr(model,key): saved[key]=getattr(model,key).copy()
    np.savez(dest/f'task{task}_{i}.npz',**saved)
    bench.cleanup()

if __name__=='__main__':
    if len(sys.argv)>1: worker(int(sys.argv[1]),int(sys.argv[2]))
    else:
        import numpy as np
        dest.mkdir(exist_ok=True)
        for t,gpu in [(2,2),(8,0),(3,3)]:
            if occupancy(gpu).get('available_mib',0)<7500: raise SystemExit('insufficient headroom')
            children=[]
            for i,seed in enumerate(['42','42','128','1729']):
                e=env_for([gpu])
                e['PYTHONHASHSEED']=seed
                children.append(subprocess.Popen([os.environ['EASY'],__file__,str(t),str(i)],env=e))
            assert [p.wait() for p in children]==[0]*4
            a=np.load(dest/f'task{t}_0.npz')
            for i in [1,2,3]:
                b=np.load(dest/f'task{t}_{i}.npz')
                print('comparison',t,i,{k:int(np.sum(a[k]!=b[k])) for k in a if not np.array_equal(a[k],b[k])},flush=True)
