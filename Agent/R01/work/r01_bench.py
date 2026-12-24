"""R01 isolated CPU reference and batch comparison. Run from R01/work."""
import time
START=time.time()
import os, sys, hashlib, json, fcntl, subprocess, uuid, logging
from pathlib import Path
import anyio, torch, numpy as np
import vla_eval
from vla_eval.orchestrator import Orchestrator
from vla_eval.protocol.numpy_codec import set_image_format
from loopskip.wam import eval_libero as ev
from loopskip.wam.harness import WAMBenchmark,WAMServer
from loopskip.wam.policy import WAMSkipPolicy
ROOT=Path(os.environ["R"])/"raw/bench"
PARENT=Path(os.environ["PARENT"])
def write(path,row):
    with path.open('a') as f: print(json.dumps(row,allow_nan=False),file=f)

class QueueBenchmark(WAMBenchmark):
    @classmethod
    def configure_render(cls,mode):
        env=dict(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',LIBGL_ALWAYS_SOFTWARE='1',MUJOCO_EGL_DEVICE_ID='8')
        assert mode=='cpu' and all(os.environ[k]==v for k,v in env.items())
        return env

    def __init__(self,jobs,out):
        super().__init__(suite='libero_spatial',task_id=0,seed=42,prefix=8,max_steps=700,videos=0,
                         video_root=out,fast_render=True)
        self.jobs=jobs
        self.out=Path(out)
    def get_tasks(self):
        return self.jobs
    def reset(self, task):
        self.cleanup()
        self.job=task['name']
        self.suite=task['suite']
        self.task_id=task['task_id']
        self.actual,=super().get_tasks()
        self.actual['episode_idx']=task['episode_idx']
        obs=super().reset(self.actual)
        from OpenGL import GL
        self.renderer=GL.glGetString(GL.GL_RENDERER).decode()
        assert 'llvmpipe' in self.renderer
        print('reset',self.job,self.renderer,self.initial_hash,flush=True)
        return obs
    def make_obs(self, raw_obs, task):
        obs=super().make_obs(raw_obs,self.actual)
        self.clock=time.monotonic_ns()
        return obs
    def step(self, action):
        now=time.monotonic_ns()
        i=len(self.actions)
        result=super().step(action)
        write(self.out/(self.job+'.jsonl'),dict(i=i,wait_ms=(now-self.clock)/1e6,action=self.actions[-1],
            state=ev.observation_state(result.obs).tolist(),done=result.done,initial=self.initial_hash,
            start=self.clock,recv=now,end=time.monotonic_ns()))
        return result
    def check_done(self,result):
        return result.done or len(self.actions)>=ev.MAX_STEPS[self.suite]
    def get_step_result(self,result):
        assert result.done or len(self.actions)==ev.MAX_STEPS[self.suite]
        return dict(super().get_step_result(result), renderer=self.renderer,instruction=self.actual['name'])

class Timed(WAMServer):
    async def on_observation(self,obs,ctx):
        obs['_arrived']=time.monotonic_ns()
        await super().on_observation(obs,ctx)
    def predict_batch(self,obs_batch,ctx_batch):
        begin=time.monotonic_ns()
        outs=super().predict_batch(obs_batch,ctx_batch)
        end=time.monotonic_ns()
        for obs,ctx,res in zip(obs_batch,ctx_batch,outs):
            key=self.sessions[ctx.session_id]
            vw=obs['images']
            sha=hashlib.sha256(vw['agentview'].tobytes()+vw['wrist'].tobytes()).hexdigest()
            row=dict(self.traces[key][-1],key=key,call=self.calls,batch=len(obs_batch),start=begin,end=end,
                     queue_ms=(begin-obs['_arrived'])/1e6,server_ms=(end-begin)/1e6,
                     commands=res['actions'].tolist(),image=sha,states=obs['states'].tolist())
            write(self.dest/'plans.jsonl',row)
        print('batch',self.calls,len(obs_batch),(end-begin)/1e6,flush=True)
        return outs
def child(folder,shard):
    logging.basicConfig(level=logging.INFO)
    params=json.loads((folder/'launch.json').read_text())
    conf=params['config']
    set_image_format('raw')
    runner=Orchestrator(conf,shard_id=int(shard),num_shards=params['n'],eval_id=params['eval_id'],no_save=False)
    result,=anyio.run(runner.run)
    assert not result.get('partial') and not result.get('num_errors')
def main(name,n,wait):
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    directory=ROOT/name
    directory.mkdir(parents=True,exist_ok=False)
    lock=(directory/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cmd=['--checkpoint',str(PARENT/'outputs/wam_libero/h8_e8_stage1_skip7/final.pt'),'--mode','4',
         '--dataset-stats','data/prepared/libero/dataset_stats.json','--text-cache','data/prepared/libero/text',
         '--video-mode','full30','--steps','2','--out',str(directory/'tasks'),'--tag',name,
         '--suites','libero_spatial,libero_10','--tasks','0','--trials','1','--seed','42',
         '--envs-per-gpu',str(n),'--max-batch-size',str(n),'--batch-wait-ms',str(wait),'--fast-render','--gpus','cpu']
    args,todo=ev.prepare_run(cmd)
    jobs=[dict(suite=s,task_id=i,name=f'{s}_task{i:02d}') for s,i in todo]
    meta=dict(cmd=cmd,n=n,eval_id=uuid.uuid4().hex,start=START,pid=os.getpid(),run_config=args.run_config,
              jobs=jobs,harness=vla_eval.__version__,threads=torch.get_num_threads())
    (directory/'plan.json').write_text(json.dumps(meta,indent=2))
    print('plan',meta,flush=True)
    policy=WAMSkipPolicy(args.checkpoint,args.dataset_stats,args.vae,args.wan,device='cpu',mode=args.mode,
        text_cache=args.text_cache,steps=args.steps,video_mode=args.video_mode,seed=args.seed)
    assert policy.payload['ema_trainable'] and (policy.action_horizon,policy.exec_prefix)==(8,8)
    set_image_format('raw')
    server=Timed(policy,False,n,wait)
    server.dest=directory
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with vla_eval.serve_background(server,host='127.0.0.1',port=0,ready_timeout=120) as handle:
        config=dict(server=dict(url=handle.url,timeout=600),output_dir=str(directory),tracking=dict(report_to='none'),
          render='cpu',benchmarks=[dict(benchmark='r01_bench:QueueBenchmark',mode='sync',episodes_per_task=1,max_steps=700,
          params=dict(jobs=jobs,out=str(directory)),recording=dict(record_step=True,record_video=False))])
        (directory/'launch.json').write_text(json.dumps(dict(meta,config=config,ready=time.time()),indent=2))
        procs=[]
        for idx in range(n):
            with (directory/f'shard{idx}.log').open('a') as log:
                procs.append(subprocess.Popen([sys.executable,'-u','-m','r01_bench','child',str(directory),str(idx)],env=env,
                                              stdout=log,stderr=subprocess.STDOUT))
        codes=[p.wait() for p in procs]
    (directory/'exit.json').write_text(json.dumps(dict(codes=codes,end=time.time(),wall_s=time.time()-START)))
    assert not any(codes),codes
if __name__=='__main__':
    if sys.argv[1]=='child':child(Path(sys.argv[2]),int(sys.argv[3]))
    else:main(sys.argv[1],int(sys.argv[2]),float(sys.argv[3]))
