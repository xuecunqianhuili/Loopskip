"""Replay the first five official expert trials. Never transmit a command or generate a result."""
import os,random,sys,hashlib,json,traceback,runpy
from pathlib import Path
import numpy as np
import twin_sim as t
from twin_render import bind
from ledger import digest,load
base=Path(os.environ['D'])
runpy.run_path(str(base/'eval/sim_entry.py'))
os.chdir(t.ROOT)
bind()
import torch
torch.set_num_threads(2)
from curobo.wrap.reacher.motion_gen import MotionGen
from script import eval_policy as native
from envs.robot.planner import CuroboPlanner
task='adjust_bottle'
cond='clean'
args,limit=t._configuration(task,cond,native)
env=native.class_decorator(task)
env.test_num=env.suc=0
g=native.generate_episode_descriptions
mod=g.__globals__
r=random.Random(42)
def h():return digest(random.getstate())
def hn():return digest([np.random.get_state()[1].tolist(),*np.random.get_state()[2:]])
def trace(*a,**kw):
    global desc
    before=h()
    official=g(*a,**kw)
    after=h()
    prior=mod['random']
    try:
        mod['random']=r
        clean=g(*a,**kw)
    finally:mod['random']=prior
    clone=np.random.RandomState()
    clone.set_state(np.random.get_state())
    idx=int(clone.choice(100))
    desc=dict(before=before,after=after,isolated=digest(r.getstate()),idx=idx,np=hn(),
              inputs=a[1],official=digest(official),dedicated=digest(clean),text=official[0]['unseen'][idx],text2=clean[0]['unseen'][idx])
    return official
native.generate_episode_descriptions=trace
random.seed(42)
i=0
seed=t.START_SEED
while i<5:
    desc={}
    before=h()
    text=t._candidate(native,env,args,seed,i)
    record=dict(i=i,seed=seed,rng_entry=before,rng_exit=h(),desc=desc)
    if text is not None:
        old=load(Path(os.environ["R13_FULL_SCENES"])/f'000-{i:03}.json')
        record.update(initial=t._fingerprint(env),original=old['instruction'],text=text)
        assert old['scene_seed']==seed and old['initial_id']==record['initial']
        assert text==desc['text']
        env.close_env(clear_cache=(i+2)%args['clear_cache_freq']==0)
        env.test_num+=1
        i+=1
    print('TRACE',json.dumps(record,ensure_ascii=False),flush=True)
    seed+=1
print('DONE',i,flush=True)
