"""CPU-only transport, chronology, immutable commit and placement regression. Not an evaluation."""
from protocol09 import *
from worker09 import PipeConnection,execute,make_server
from inference import Resident,initial_noise
from concurrent.futures import ThreadPoolExecutor
import asyncio, tempfile, multiprocessing as mp
from types import SimpleNamespace
import numpy as np
import torch
from vla_eval.benchmarks.base import StepBenchmark,StepResult
from vla_eval.runners import SyncEpisodeRunner


class Scene(StepBenchmark):
    def __init__(self,s,success):
        super().__init__()
        self.s=s
        self.success=success
        self._env=self
        self.initial_hash=raw_sha(self.get_sim_state(),'<f8')
        self.actions=[]

    def get_tasks(self): return [self.s]
    def get_sim_state(self): return np.array([self.s['slot'],.1],dtype=np.float64)
    def reset(self,task): return None
    def step(self,action):
        self.actions.append(action['actions'].tolist())
        return StepResult(None,0.,len(self.actions)==self.success,{})
    def make_obs(self,raw_obs,task):
        step=len(self.actions)
        if step%8: return dict(physical_step=step)
        img=np.full((256,256,3),task['slot'],np.uint8)
        return dict(physical_step=step,images=dict(agentview=img,wrist=img),states=np.ones(8),
                    task_description='CPU test',contact_delta=0.)
    def get_step_result(self,step_result):
        return dict(success=step_result.done,action_sha256=raw_sha(self.actions),initial_state_sha256=self.initial_hash)


def simulate(pipe,s):
    with pipe:
        assert pipe.recv()==s
        idx=s['slot']
        scene=Scene(s,[1,8,9,0][idx])
        conn=PipeConnection(pipe,scene,s)
        result=asyncio.run(SyncEpisodeRunner().run_episode(scene,dict(s,episode_idx=s['episode']),
                conn,max_steps=MAX_STEPS[s['suite']]))
        success=result['metrics']['success']
        pipe.send(('end',dict(initial_state=conn.state,initial_state_sha256=scene.initial_hash,
             commands=scene.actions,steps=result['steps'],action_sha256=result['metrics']['action_sha256'],
             success=success,terminal='success' if success else 'timeout',request_ms=conn.times,wall_s=1.)))


class CPU(Resident):
    def __init__(self,seed):
        self.pad_image=torch.zeros(3,224,448)
        self.pad_state=np.zeros(8,np.float32)
        self.pad_prompt='padding'
        self.action_horizon=self.exec_prefix=8
        self.n=5
        self.noise_seed=seed
        self.case='cpu'
        self.count=0

    def inputs(self,images,states,prompts):
        assert tuple(images.shape)==(4,3,224,448)
        for i in range(4):
            padded=self.count>=[1,1,2,50][i]
            assert (prompts[i]=='padding')==padded
            if padded:
                assert not states[i].any() and not images[i].any()
            else:
                assert states[i].all() and images[i].any()
        self.count+=1
        return initial_noise(4,'cpu',8,self.noise_seed)

    def plan(self,x,events=None):
        return x


def test_wave(wave,top,seed):
    server=make_server(CPU(seed))
    with ThreadPoolExecutor(max_workers=4) as pool:
        pairs=[mp.Pipe() for _ in range(4)]
        fut=[pool.submit(simulate,pair[1],s) for pair,s in zip(pairs,wave['slots'])]
        rows=execute(server,dict(case='cpu'),top,wave,[p[0] for p in pairs])
        for p,_ in pairs: p.close()
        for f in fut: f.result()
    assert [r['steps'] for r in rows]==[1,8,9,400]
    assert [r['success'] for r in rows]==[True,True,True,False]
    assert server.calls==50 and server.requests==54 and server.policy.count==50
    return [r['action_sha256'] for r in rows]


def main():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
    for i in range(1,256):
        gpu=[j for j in IDS if (i>>j)&1]
        top,waves,reps=build(gpu)
        assert len(waves)==500 and len(top)==len(gpu) and len(reps)==8
    p=plan(list(IDS))
    assert plan(list(IDS))==p
    assert test_wave(waves[0],top[0],42)==test_wave(waves[0],top[0],42)!=test_wave(waves[0],top[0],43)
    hist=read(R08/f'plans/{HIST}.json')['config']['placement']
    moved=sum(hist[s['suite']+'/'+str(s['task_id'])][0]!=w['gpu'] for w in waves for s in w['slots'])
    moved_slot=sum(hist[s['suite']+'/'+str(s['task_id'])][1]!=s['slot'] for w in waves for s in w['slots'])
    assert moved==8
    with tempfile.TemporaryDirectory(dir=OUT/'runtime') as folder:
        path=Path(folder)/'wave_test.json'
        atomic(path,dict(id=42))
        atomic(path,dict(id=42))
        path.with_suffix('.tmp').write_text('{')
        try: atomic(path,dict(id=43))
        except AssertionError: pass
        else: raise AssertionError('silent overwrite')
        assert read(path)==dict(id=42)
    assert not torch.cuda.is_initialized()
    proof=dict(status='PASS',kind='CPU plumbing test only',real_trials=0,cuda_initialized=False,
              topologies=255,waves_each=500,repeats_each=8,steps=[1,8,9,400],batch_calls=50,
              active_requests=54,placeholder_rows=146,immutable=True,changed_gpu=moved,
              changed_slot=moved_slot,noise={str(k):noise_hash(k) for k in (42,43)},
              code=p['protocol']['code'],harness=p['protocol']['version']['vla_eval'])
    save(C/'eval_cpu.json',proof)
    print(proof)


if __name__=='__main__': main()
