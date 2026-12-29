"""Fixed original B4 slots: R17 native prefix replay or SyncEpisodeRunner.
The only pending command prefix lives in the client. The service generates H
commands in one call. Its generic asynchronous action buffer is never used.
"""
import asyncio, multiprocessing as mp, os, sys, time, traceback
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from evalproto import D,MAP,MAX_STEPS,raw_sha,rendering,env_for
from eval17 import follow_parent,classify_slot_error
from collect17 import hashes
from simrootsc import root_key
from devices import gl_uuid

def timing(t0,start,end,a,b):
    return dict(reset_start_ns=t0,start_ns=start,end_ns=end,request_start_ns=a,request_end_ns=b,
                request_ms=[(v-u)*1e-6 for u,v in zip(a,b,strict=True)],planning_s=(sum(b)-sum(a))*1e-9,
                episode_s=(end-start)*1e-9,wall_s=(end-t0)*1e-9)

def native_resets(pipe,i,native):
    from env17 import Sim
    from adapter.eval_libero import observation_state,camera_images
    E=10 if native else 8
    H=32 if native else 8
    class Sim10(Sim):
        def _observation(self):
            out={'physical_step':self.steps}
            if self.steps%E==0:
                a,b=camera_images(self.obs)
                out.update(states=observation_state(self.obs),task_description=self.language,
                    contact_delta=float(np.linalg.norm(self.obs['robot0_gripper_qpos']-self.prev_grip)),
                    images={'agentview':a,'wrist':b})
            return out
        def step(self,command):
            cmd=np.asarray(command,dtype=np.float32)
            assert cmd.shape==(7,) and np.isfinite(cmd).all() and not self.success and self.steps<self.limit
            self.prev_grip=self.obs['robot0_gripper_qpos'].copy()
            self.cameras.enable((self.steps+1)%E==0)
            self.obs,_,done,_=self.env.step(cmd.tolist())
            self.steps+=1;self.success=bool(done)
            assert self.env.env.timestep==30+self.steps
            return self._observation(),self.success
    sim=Sim10() if native else Sim()
    try:
        while True:
            job=pipe.recv()
            if job is None:return
            slot,prefix,checks=job
            root=slot['native_root']
            assert slot['slot']==root['slot']==i and root['root_key']==slot['root_key']
            t0=time.perf_counter_ns()
            with patch('env17.key',root_key):obs=sim.reset(root)
            full=sim.state()
            initial=sim.stable.tolist()
            assert raw_sha(initial,'<f8')==root['stable_sha256']
            assert len(prefix)==len(checks)*E
            for k,cmd in enumerate(prefix):
                if k%E==0:
                    got=[sim.state(),hashes(obs)['input_sha256']]
                    assert got==checks[k//E],('prefix drift',root['root_key'],i,k,got,checks[k//E])
                obs,success=sim.step(cmd)
                assert not success and sim.steps<sim.limit
            start=time.perf_counter_ns()
            commands=[];a=[];b=[]
            while True:
                assert sim.steps==obs['physical_step']==len(prefix)+E*len(a)
                state=sim.state()
                a.append(time.perf_counter_ns())
                pipe.send(('obs',obs,state))
                actions=pipe.recv()
                b.append(time.perf_counter_ns())
                assert actions.shape==(H,7) and actions.dtype==np.float32 and np.isfinite(actions).all()
                for cmd in actions[:E]:
                    obs,success=sim.step(cmd)
                    commands.append(cmd.tolist())
                    if success or sim.steps==sim.limit:break
                del actions
                if success or sim.steps==sim.limit:
                    end=time.perf_counter_ns()
                    assert len(prefix)+len(commands)==sim.steps
                    pipe.send(('end',dict(initial_state=initial,initial_state_sha256=root['stable_sha256'],
                        raw_state_sha256=root['raw_sha256'],initial_canonical_sha256=full,
                        end_state=sim.state(),commands=commands,steps=sim.steps,action_sha256=raw_sha(commands),
                        success=bool(success),terminal='success' if success else 'timeout',**timing(t0,start,end,a,b))))
                    break
    finally:sim.close()

def official(pipe,i,native):
    from fullbench import ResumeBenchmark
    from adapter.harness import WAMBenchmark
    from vla_eval.runners import SyncEpisodeRunner
    from vla_eval.protocol.numpy_codec import set_image_format
    set_image_format('raw')
    if native:
        import torch, random
        from evalplansc import R08
        sys.path.insert(0,str(R08/'src'))
        try:
            from simulation import _snapshot
            from waves import bit_hash
        finally:sys.path.pop(0)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        assert not torch.cuda.is_initialized()
    E=10 if native else 8
    H=32 if native else 8
    class Benchmark(WAMBenchmark if native else ResumeBenchmark):
        def reset(self,task):
            self.reset_start_ns=time.perf_counter_ns()
            obs=super().reset(task)
            self.start_ns=time.perf_counter_ns()
            self.stop_ns=None
            return obs
        async def get_observation(self):
            if native and not self.actions:
                self.snapshot=_snapshot(self)
            return await super().get_observation()
        def step(self,action):
            r=super().step(action)
            if r.done or len(self.actions)==MAX_STEPS[self.suite]:
                self.stop_ns=time.perf_counter_ns()
            return r
    class Connection:
        async def start_episode(self,payload):
            assert payload['task']['episode_idx']==e
            self.a=[];self.b=[];self.n=0
            self.initial=np.asarray(bench._env.get_sim_state(),dtype='<f8').tolist()
            assert raw_sha(self.initial,'<f8')==bench.initial_hash
            self.extra=dict(raw_state_sha256=raw_sha(bench.initial_states[e],'<f8'))
            if native:self.extra.update(stabilized_state_hash=bit_hash(bench.snapshot),snapshot=bench.snapshot)
        async def act(self,obs):
            assert self.n==obs['physical_step']
            j=self.n%E
            if j==0:
                if native and self.n==0:self.extra.update(first_frame_hash=bit_hash(obs))
                self.a.append(time.perf_counter_ns())
                pipe.send(('obs',obs,None))
                actions=pipe.recv()
                self.b.append(time.perf_counter_ns())
                assert actions.shape==(H,7) and actions.dtype==np.float32 and np.isfinite(actions).all()
                self.prefix=actions[:E].copy()
            self.n+=1
            return {'actions':self.prefix[j].copy()}
        async def end_episode(self,r):
            assert self.n==r['steps']==len(bench.actions)
            assert r['metrics']['action_sha256']==raw_sha(bench.actions)
            assert r['metrics']['initial_state_sha256']==bench.initial_hash
            del self.prefix
    bench=None;last=None
    runner=SyncEpisodeRunner()
    try:
        while True:
            job=pipe.recv()
            if job is None:return
            s,prefix,checks=job
            assert s['slot']==i and not prefix and not checks
            suite,t,e=s['suite'],s['task_id'],s['episode']
            if native or last!=(suite,t) or e<=bench.last:
                if bench is not None:bench.cleanup()
                if native:
                    random.seed(42);np.random.seed(42);torch.manual_seed(42)
                bench=Benchmark(suite=suite,task_id=t,seed=42,prefix=E,fast_render=True,
                    max_steps=MAX_STEPS[suite],videos=0,video_root=(D/'native_e' if native else D)/'recordings')
                task,=bench.get_tasks()
                last=(suite,t)
            if native:assert task['task_obj'].name==s['task_name'] and not torch.cuda.is_initialized()
            conn=Connection()
            result=asyncio.run(runner.run_episode(bench,dict(task,episode_idx=e),conn,max_steps=MAX_STEPS[suite]))
            m=result['metrics']
            bench.egl.make_current()
            assert gl_uuid()==MAP[int(os.environ['R08_GPU'])]['visible']
            pipe.send(('end',dict(initial_state=conn.initial,initial_state_sha256=bench.initial_hash,
                commands=bench.actions,steps=result['steps'],action_sha256=m['action_sha256'],
                success=bool(m['success']),terminal='success' if m['success'] else 'timeout',
                **conn.extra,**timing(bench.reset_start_ns,bench.start_ns,bench.stop_ns,conn.a,conn.b))))
    finally:
        if bench is not None:bench.cleanup()

def client(pipe,i,parent,g,formal,native):
    follow_parent(parent)
    try:
        env=env_for([g])
        for k in ('CUDA_VISIBLE_DEVICES','R08_GPU','MUJOCO_EGL_DEVICE_ID'):
            os.environ[k]=env[k]
        if formal and native:
            os.environ['CUDA_VISIBLE_DEVICES']=''
            # R08-C children rely on explicit EGL device mapping and no CUDA.
            from devices import egl_id
            assert egl_id(g)==MAP[g]['visible']
        else:rendering()
        (official if formal else native_resets)(pipe,i,native)
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        finally:raise
    finally:pipe.close()

@contextmanager
def clients(journal,formal,native,gpus):
    ctx=mp.get_context('spawn')
    pipes=[];procs=[]
    assert len(gpus)==4
    try:
        for i in range(4):
            a,b=ctx.Pipe()
            p=ctx.Process(target=client,args=(b,i,os.getpid(),gpus[i],formal,native))
            p.start();b.close()
            pipes.append(a);procs.append(p)
            journal.event('client_spawn',slot=i,child_pid=p.pid,egl_gpu=gpus[i])
        yield pipes,procs
        for pipe in pipes:pipe.send(None)
        for p in procs:
            p.join(120)
            if p.exitcode is not None and p.exitcode<0:raise EOFError('slot terminated')
            assert p.exitcode==0
    except BaseException as exc:
        if classify_slot_error(exc,procs,journal):raise SystemExit(75) from exc
        raise
    finally:
        for pipe in pipes:pipe.close()
        for p in procs:
            if p.is_alive():
                p.terminate();p.join(20)
                if p.is_alive():p.kill()
            p.join()
        journal.event('clients_closed',exit_codes=[p.exitcode for p in procs])
