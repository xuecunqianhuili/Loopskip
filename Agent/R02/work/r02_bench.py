"""R02 resident, synchronous LIBERO service using the local vla-eval API."""
from __future__ import annotations
import time
START=time.time()
import argparse,fcntl,hashlib,json,logging,math,os,re,sqlite3,subprocess,sys,uuid
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]/'raw/bench'

def read(path):
    return json.loads(path.read_text())

def append(path,row):
    with path.open('a') as f:
        print(json.dumps(row,allow_nan=False,separators=(',',':')),file=f)

def save(path,row):
    data=json.dumps(row,allow_nan=False,indent=2)
    with path.open('x') as f:f.write(data+'\n')

def parse_deadline(text):
    if not text:return None
    t=datetime.fromisoformat(text.replace('Z','+00:00'))
    if not t.tzinfo:raise ValueError('Include UTC offset or Z')
    return t.timestamp()

def stopping(root,deadline):
    return (deadline is not None and time.time()>=deadline) or (root/'STOP').exists()

def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True)
    p.add_argument('--jobs',type=Path)
    p.add_argument('--shards',type=int)
    p.add_argument('--batch',type=int)
    p.add_argument('--wait-ms',type=float)
    p.add_argument('--deadline',help='ISO-8601 latest dispatch timestamp with offset')
    p.add_argument('--worker',type=int,help=argparse.SUPPRESS)
    p.add_argument('--launch',type=Path,help=argparse.SUPPRESS)
    g=p.add_mutually_exclusive_group()
    for mode in ['resume','status','export','dry-run']:g.add_argument('--'+mode,action='store_true')
    opts=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',opts.name):p.error('Invalid run name')
    return opts

if __name__=='__main__':
    cli=options()
    if cli.status or cli.export:
        from bench_records import status,export
        fn=status if cli.status else export
        print(json.dumps(fn(ROOT/cli.name),ensure_ascii=False))
        sys.exit(0)

import anyio,numpy as np,torch,vla_eval
from vla_eval.orchestrator import Orchestrator
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.protocol.numpy_codec import set_image_format
from loopskip.wam import eval_libero as ev
from loopskip.wam.harness import WAMBenchmark,WAMServer
from r02_infer import LABELS,load_policy,predict_mixed,STUDENT,STATS,JOINT,WAN,VAE,TEXT

class R02Queue(WAMBenchmark):
    @classmethod
    def configure_render(cls,mode):
        env=dict(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',LIBGL_ALWAYS_SOFTWARE='1',MUJOCO_EGL_DEVICE_ID='8')
        assert mode=='cpu' and all(os.environ[k]==v for k,v in env.items())
        return env

    def __init__(self,jobs,out):
        super().__init__(suite='libero_spatial',task_id=0,seed=42,prefix=8,max_steps=700,
                         videos=0,video_root=out,fast_render=True)
        self.jobs=jobs
        self.out=Path(out)

    def get_tasks(self):
        return self.jobs

    def reset(self, task):
        self.cleanup()
        self.name=task['name']
        self.suite=task['suite']
        self.task_id=task['task']
        self.actual,=super().get_tasks()
        self.actual['episode_idx']=task['init']
        obs=super().reset(self.actual)
        from OpenGL import GL
        self.renderer=GL.glGetString(GL.GL_RENDERER).decode()
        assert 'llvmpipe' in self.renderer
        self.eid=self._recorder.eid
        self.step_file=self.out/'traces'/(self.eid+'.steps.jsonl')
        env=self._env.env
        self.goal_specs=env.parsed_problem['goal_state']
        self.goals={}
        # Observe only the predicates evaluated by the simulator itself.
        original=env._eval_predicate
        def trace_predicate(state):
            result=original(state)
            self.goals[tuple(state)]=bool(result)
            return result
        env._eval_predicate=trace_predicate
        self.names=list(dict.fromkeys([*env.obj_of_interest,*env.objects_dict]))
        self.capture_errors=set()
        self.initial_objects=self.objects()[0]
        print('reset',self.name,self.eid,self.renderer,self.initial_hash,flush=True)
        return obs

    def objects(self):
        env=self._env.env
        objects,grasp={},{}
        for name in self.names:
            try:
                pos=env.object_states_dict[name].get_geom_state()['pos']
                objects[name]=np.asarray(pos,dtype=float).tolist()
            except (AttributeError,KeyError,TypeError,IndexError) as e:
                self.capture_errors.add(f'{name}:pos:{type(e).__name__}')
            if name in env.objects_dict or name in env.fixtures_dict:
                try:
                    item=env.get_object(name)
                    grasp[name]=bool(env._check_grasp(env.robots[0].gripper,item.contact_geoms))
                except (AttributeError,KeyError,ValueError,TypeError,IndexError,AssertionError) as e:
                    self.capture_errors.add(f'{name}:grasp:{type(e).__name__}')
        return objects,grasp

    def make_obs(self,raw_obs,task):
        obs=super().make_obs(raw_obs,self.actual)
        self.clock=time.monotonic_ns()
        return obs

    def step(self,action):
        now=time.monotonic_ns()
        i=len(self.actions)
        self.goals={}
        result=super().step(action)
        positions,grasp=self.objects()
        append(self.step_file,dict(i=i,wait_ms=(now-self.clock)/1e6,action=self.actions[-1],
            state=ev.observation_state(result.obs).tolist(),done=bool(result.done),initial=self.initial_hash,
            start=self.clock,recv=now,end=time.monotonic_ns(),objects=positions,grasp=grasp,
            goals=[self.goals.get(tuple(g)) for g in self.goal_specs]))
        return result

    def check_done(self,result):
        return result.done or len(self.actions)>=ev.MAX_STEPS[self.suite]

    def get_step_result(self,result):
        assert result.done or len(self.actions)==ev.MAX_STEPS[self.suite]
        return dict(super().get_step_result(result),renderer=self.renderer,instruction=self.actual['name'],
                    goal_specs=self.goal_specs,initial_objects=self.initial_objects,
                    objects_of_interest=list(self._env.obj_of_interest),capture_errors=sorted(self.capture_errors))

class MixedServer(WAMServer):
    def __init__(self,policy,batch,wait_ms,out):
        super().__init__(policy,False,batch,wait_ms)
        self.fixed_wait=wait_ms/1000
        self.dest=Path(out)/'traces'

    async def on_episode_start(self,config,ctx):
        # Session id is reused on a shard. Episode id, client and server logs are unique.
        await PredictModelServer.on_episode_start(self,config,ctx)
        job=config['task']
        self.sessions[ctx.session_id]=dict(eid=ctx.episode_id,name=job['name'],policy=job['policy'],plans=0)
        assert ctx.session_id not in self._chunk_buffers

    async def on_episode_end(self,result,ctx):
        await super().on_episode_end(result,ctx)
        self.sessions.pop(ctx.session_id,None)

    async def on_observation(self,obs,ctx):
        obs['_arrived']=time.monotonic_ns()
        await super().on_observation(obs,ctx)

    def predict_batch(self,obs_batch,ctx_batch):
        t0=time.monotonic_ns()
        rows=[];inputs=[]
        for obs,ctx in zip(obs_batch,ctx_batch):
            row=self.sessions[ctx.session_id]
            assert ctx.episode_id==row['eid'] and obs['physical_step']==8*row['plans']
            if row['plans']==0:assert obs['contact_delta']==0
            v=obs['images']
            img=ev.format_views((v['agentview'],v['wrist']))
            rows.append(row)
            inputs.append((img,obs['states'],obs['task_description'],float(obs['contact_delta'])))
        assert len(set(r['eid'] for r in rows))==len(rows)
        outputs=predict_mixed(self.policy,inputs,[r['policy'] for r in rows])
        actions=[ev.to_libero_actions(raw) for raw,tel in outputs]
        end=time.monotonic_ns()
        self.calls+=1
        self.requests+=len(rows)
        # The local PredictModelServer waits AFTER the previous response.
        # A lone live session cannot form a batch; skip the grace period.
        live=len(self.sessions)
        self.max_wait_time=self.fixed_wait if live>1 else 0.
        for obs,ctx,row,(raw,log),cmd in zip(obs_batch,ctx_batch,rows,outputs,actions):
            v=obs['images']
            sha=hashlib.sha256(v['agentview'].tobytes()+v['wrist'].tobytes()).hexdigest()
            append(self.dest/(row['eid']+'.plans.jsonl'),dict(log,
                name=row['name'],eid=row['eid'],call=self.calls,batch=len(rows),active=live,
                wait_after_ms=self.max_wait_time*1000,start=t0,end=end,physical_step=obs['physical_step'],
                queue_ms=(t0-obs['_arrived'])/1e6,server_ms=(end-t0)/1e6,
                commands=cmd.tolist(),denormalized=raw.tolist(),image=sha,
                states=obs['states'].tolist(),contact_delta=obs['contact_delta']))
            row['plans']+=1
        print('batch',self.calls,len(rows),round((end-t0)/1e6),[r['name'] for r in rows],flush=True)
        return [{'actions':cmd} for cmd in actions]

class CutoffRunner(Orchestrator):
    """A claim-time guard on this process's native RecordingStore only."""
    async def _run_benchmark(self,cfg):
        store=self._store
        claim=store.claim
        def guarded(*args):
            if stopping(self._output_dir,self.deadline):
                print('stop dispatch',time.time(),flush=True)
                return None
            item=claim(*args)
            if item is not None:print('claim',time.time(),item,flush=True)
            return item
        store.claim=guarded
        try:return await super()._run_benchmark(cfg)
        finally:store.claim=claim

def child(path,index):
    logging.basicConfig(level=logging.INFO)
    launch=read(path)
    set_image_format('raw')
    runner=CutoffRunner(launch['config'],shard_id=index,num_shards=launch['shards'],
                        eval_id=launch['eval_id'],no_save=False)
    runner.deadline=launch['deadline']
    result,=anyio.run(runner.run)
    if result.get('partial') or result.get('num_errors'):
        print('partial or framework error',result.get('partial'),result.get('num_errors'),flush=True)
        sys.exit(2)

def jobs_from(path):
    src=read(path)
    jobs=src['jobs'] if isinstance(src,dict) else src
    norm=[]
    for record in jobs:
        policy,suite,task,init=[record[k] for k in ('policy','suite','task','init')]
        if policy not in LABELS or suite not in ev.SUITES or type(task)!=int or type(init)!=int or not 0<=task<10 or not 0<=init<50:
            raise ValueError(record)
        norm.append(dict(policy=policy,suite=suite,task=task,init=init,name=f'{policy}_{suite}_t{task:02d}_i{init:02d}'))
    if not norm or len(set(j['name'] for j in norm))!=len(norm):raise ValueError('Empty or duplicate jobs')
    return norm

def fingerprint():
    files=[Path(__file__).resolve(),Path(__file__).with_name('r02_infer.py')]
    files.extend(Path('loopskip/wam')/(x+'.py') for x in ('batched','harness','eval_libero','policy','model','router','rendering'))
    package=Path(vla_eval.__file__).parent
    files.extend(package/p for p in ('orchestrator.py','recording.py','model_servers/predict.py'))
    return dict(sources={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        weights={str(f.resolve()):[f.stat().st_size,f.stat().st_mtime_ns] for f in (STUDENT,JOINT,STATS,VAE)},
        torch=str(torch.__version__),threads=torch.get_num_threads(),harness=vla_eval.__version__,
        device='CPU',precision='FP32',seed=42,settling=30,H=8,E=8,N=2,ema=True,fixed_noise=True,
        thresholds=[.08,.16,.12],max_steps=ev.MAX_STEPS,fast_render=True,mode='sync',
        idle_wait='0ms when only one active session after inference')

def launch(cli):
    root=ROOT/cli.name
    deadline=parse_deadline(cli.deadline)
    if cli.resume:plan=read(root/'plan.json')
    else:plan={}
    if cli.jobs:jobs=jobs_from(cli.jobs)
    else:jobs=plan.get('jobs')
    if not jobs:raise ValueError('Supply --jobs JSON')
    settings=dict(jobs=jobs,shards=cli.shards if cli.shards is not None else plan.get('shards',2),
                  batch=cli.batch if cli.batch is not None else plan.get('batch',2),
                  wait_ms=cli.wait_ms if cli.wait_ms is not None else plan.get('wait_ms',1500.),**fingerprint())
    n,batch,wait=[settings[k] for k in ('shards','batch','wait_ms')]
    if not (1<=batch<=n and math.isfinite(wait) and wait>=0):raise ValueError('Invalid batch configuration')
    if cli.dry_run:
        print(json.dumps(settings));return
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and not sys.flags.optimize
    root.mkdir(parents=True,exist_ok=cli.resume)
    lock=(root/'run.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Refusing duplicate active run')
    if cli.resume:
        for k,v in settings.items():
            if plan[k]!=v:raise ValueError(f'Resume changed pinned {k}')
        if deadline is None:deadline=plan['deadline']
        from bench_records import recover
        if not recover(root):
            from bench_records import export
            print(json.dumps(export(root)));return
    else:
        # The native claim method starts with contiguous home blocks per shard.
        # Interleave those blocks to let the first two requested jobs start first.
        queue=[row for i in range(n) for row in jobs[i::n]]
        plan=dict(settings,queue=queue,name=cli.name,eval_id=uuid.uuid4().hex,start=START,deadline=deadline)
        save(root/'plan.json',plan)
    if stopping(root,deadline):
        print('Dispatch cutoff already reached');return
    (root/'traces').mkdir(exist_ok=True)
    attempt=root/('attempt-'+str(time.time_ns()))
    attempt.mkdir()
    save(attempt/'start.json',dict(pid=os.getpid(),start=START,deadline=deadline))
    print('launch',root,plan['eval_id'],len(jobs),n,batch,wait,flush=True)
    # Initialize only this copy's LIBERO config paths.
    from loopskip.data.libero_datamodule import benchmark_module
    benchmark_module()
    policy=load_policy()
    set_image_format('raw')
    server=MixedServer(policy,batch,wait,root)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    procs=[]
    with vla_eval.serve_background(server,host='127.0.0.1',port=0,ready_timeout=120) as handle:
        config=dict(server=dict(url=handle.url,timeout=600),output_dir=str(root),tracking=dict(report_to='none'),
            render='cpu',benchmarks=[dict(benchmark='r02_bench:R02Queue',mode='sync',episodes_per_task=1,max_steps=700,
                params=dict(jobs=plan['queue'],out=str(root)),recording=dict(record_step=True,record_video=False))])
        path=attempt/'launch.json'
        save(path,dict(config=config,eval_id=plan['eval_id'],deadline=deadline,shards=n,ready=time.time()))
        for i in range(n):
            with (attempt/f'shard{i}.log').open('x') as log:
                proc=subprocess.Popen([sys.executable,'-u','-m','r02_bench','--name',cli.name,
                    '--worker',str(i),'--launch',str(path)],env=env,stdout=log,stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),))
                procs.append(proc)
        save(attempt/'children.json',[p.pid for p in procs])
        codes=[p.wait() for p in procs]
    save(attempt/'exit.json',dict(codes=codes,end=time.time()))
    from bench_records import export
    summary=export(root)
    print(json.dumps(summary),flush=True)
    if any(codes) or (summary['missing'] and not stopping(root,deadline)):sys.exit(2)

if __name__=='__main__':
    if cli.worker is not None:child(cli.launch,cli.worker)
    else:launch(cli)
