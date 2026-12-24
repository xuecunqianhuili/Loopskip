"""R03 resident, synchronous LIBERO service using the local vla-eval API."""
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
    p.add_argument('--reset',choices=('sequence','direct'),help='05 reset order (default) or independent cold reset')
    p.add_argument('--order',choices=('dynamic','fifo','shard'),help='native dynamic, ordered claims or pinned round robin')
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
LABELS=('J','D1','D2','B1','B2','Sel','Rand')
H,E,N=32,10,2

def device_mapping():
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
    egl=os.environ.get('MUJOCO_EGL_DEVICE_ID','')
    if not re.fullmatch(r'[0-6]',gpu) or not re.fullmatch(r'[0-6]',egl):
        raise RuntimeError('R03 requires an explicit single CUDA and EGL mapping within 0-6')
    if os.getenv('PYTORCH_NVML_BASED_CUDA_CHECK')=='1' or os.getenv('LIBGL_ALWAYS_SOFTWARE')=='1':
        raise RuntimeError('R03 expects CUDA runtime and hardware EGL')
    if os.getenv('MUJOCO_GL')!='egl' or os.getenv('PYOPENGL_PLATFORM')!='egl':
        raise RuntimeError('R03 requires EGL')
    if os.getenv('WAM_EVAL_GRAPHS')=='1':
        raise RuntimeError('Disable WAM_EVAL_GRAPHS for mixed eager batched inference')
    return gpu,egl

def peak():
    return dict(peak_gpu_MiB=torch.cuda.max_memory_allocated(0)/1048576,
                peak_reserved_MiB=torch.cuda.max_memory_reserved(0)/1048576)

def random_stream(job):
    # Per-episode PCG64 streams are invariant to interleaving, order and retry.
    if job['policy']!='Rand':return None
    seed=f"161203|{job['suite']}|{job['task']}|{job['init']}"
    return np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(seed.encode()).digest(),'big')))

class R03Queue(WAMBenchmark):
    @classmethod
    def configure_render(cls,mode):
        _,egl=device_mapping()
        assert mode=='gpu'
        return dict(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID=egl)

    def __init__(self,jobs,out,reset_mode='sequence'):
        self.reset_mode=reset_mode
        self.next_key=None
        super().__init__(suite='libero_spatial',task_id=0,seed=42,prefix=E,max_steps=700,
                         videos=0,video_root=out,fast_render=True)
        self.jobs=jobs
        self.out=Path(out)

    def get_tasks(self):
        return self.jobs

    def reset(self, task):
        t0=time.monotonic()
        key=(task['suite'],task['task'],task['init'])
        sequential=self.reset_mode=='sequence'
        reuse=sequential and self.next_key==key and self._env is not None
        self.next_key=None
        self.name=task['name']
        first=task['init']
        if not reuse:
            self.cleanup()
            self.suite=task['suite']
            self.task_id=task['task']
            self.actual,=super().get_tasks()
            if sequential:first=0
        # 05 resets this simulator in initial-state order. Rebuild the prefix
        # after a task switch or retry without dispatching any model calls.
        self.reset_hashes={}
        for i in range(first,task['init']+1):
            self.actual['episode_idx']=i
            obs=super().reset(self.actual)
            self.reset_hashes[str(i)]=self.initial_hash
        self.reset_ms=1000*(time.monotonic()-t0)
        self.reused_env=reuse
        from OpenGL import GL
        self.renderer=GL.glGetString(GL.GL_RENDERER).decode()
        if 'nvidia' not in GL.glGetString(GL.GL_VENDOR).decode().lower():raise RuntimeError(f'Unexpected renderer {self.renderer}')
        self.eid=self._recorder.eid
        self.step_file=self.out/'traces'/(self.eid+'.steps.jsonl')
        env=self._env.env
        self.goal_specs=env.parsed_problem['goal_state']
        self.goals={}
        # Observe only the predicates evaluated by the simulator itself.
        original=env._eval_predicate
        self.original_predicate=original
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
        self._env.env._eval_predicate=self.original_predicate
        self.next_key=(self.suite,self.task_id,self.episode+1)
        return dict(super().get_step_result(result),renderer=self.renderer,instruction=self.actual['name'],
                    reset_mode=self.reset_mode,reused_env=self.reused_env,reset_hashes=self.reset_hashes,reset_ms=self.reset_ms,
                    goal_specs=self.goal_specs,initial_objects=self.initial_objects,
                    objects_of_interest=list(self._env.obj_of_interest),capture_errors=sorted(self.capture_errors))

class MixedServer(WAMServer):
    def __init__(self,policy,batch,wait_ms,out):
        super().__init__(policy,False,batch,wait_ms)
        assert (policy.action_horizon,self.chunk_size)==(H,E)
        self.fixed_wait=wait_ms/1000
        self.dest=Path(out)/'traces'

    async def on_episode_start(self,config,ctx):
        # Session id is reused on a shard. Episode id, client and server logs are unique.
        await PredictModelServer.on_episode_start(self,config,ctx)
        job=config['task']
        self.sessions[ctx.session_id]=dict(eid=ctx.episode_id,name=job['name'],policy=job['policy'],plans=0,rng=random_stream(job))
        assert ctx.session_id not in self._chunk_buffers
        self.max_wait_time=self.fixed_wait if len(self.sessions)>1 else 0.

    async def on_episode_end(self,result,ctx):
        await super().on_episode_end(result,ctx)
        self.sessions.pop(ctx.session_id,None)
        self.max_wait_time=self.fixed_wait if len(self.sessions)>1 else 0.

    async def on_observation(self,obs,ctx):
        obs['_arrived']=time.monotonic_ns()
        await super().on_observation(obs,ctx)

    def predict_batch(self,obs_batch,ctx_batch):
        t0=time.monotonic_ns()
        rows=[];inputs=[]
        for obs,ctx in zip(obs_batch,ctx_batch):
            row=self.sessions[ctx.session_id]
            assert ctx.episode_id==row['eid'] and obs['physical_step']==E*row['plans']
            if row['plans']==0:assert obs['contact_delta']==0
            v=obs['images']
            img=ev.format_views((v['agentview'],v['wrist']))
            rows.append(row)
            inputs.append((img,obs['states'],obs['task_description'],float(obs['contact_delta'])))
        assert len(set(r['eid'] for r in rows))==len(rows)
        draws=[r['rng'].random() if r['rng'] is not None else None for r in rows]
        from r03_infer import predict_mixed
        outputs=predict_mixed(self.policy,inputs,[r['policy'] for r in rows],draws=draws)
        assert len(outputs)==len(rows)
        actions=[ev.to_libero_actions(raw) for raw,tel in outputs]
        assert all(a.shape==(H,7) and np.isfinite(a).all() for a in actions)
        end=time.monotonic_ns()
        self.calls+=1
        self.requests+=len(rows)
        # The local PredictModelServer waits AFTER the previous response.
        # A lone live session cannot form a batch; skip the grace period.
        live=len(self.sessions)
        self.max_wait_time=self.fixed_wait if live>1 else 0.
        memory=peak()
        for slot,(obs,ctx,row,(raw,log),cmd,draw) in enumerate(zip(obs_batch,ctx_batch,rows,outputs,actions,draws)):
            v=obs['images']
            sha=hashlib.sha256(v['agentview'].tobytes()+v['wrist'].tobytes()).hexdigest()
            append(self.dest/(row['eid']+'.plans.jsonl'),dict(log,
                name=row['name'],eid=row['eid'],call=self.calls,batch=len(rows),active=live,
                sid=ctx.session_id,batch_index=slot,rand_draw=draw,**memory,
                wait_after_ms=self.max_wait_time*1000,start=t0,end=end,physical_step=obs['physical_step'],
                queue_ms=(t0-obs['_arrived'])/1e6,server_ms=(end-t0)/1e6,
                commands=cmd.tolist(),denormalized=raw.tolist(),image=sha,
                states=obs['states'].tolist(),contact_delta=obs['contact_delta']))
            row['plans']+=1
        print('batch',time.time(),self.calls,len(rows),round((end-t0)/1e6),[r['name'] for r in rows],flush=True)
        return [{'actions':cmd} for cmd in actions]

def ordered_claim(store,order,eval_id,shard_id,task_idx,num_shards):
    # Only this queue uses the optional order rule. Keep the harness recording
    # transaction, done flags, shard ownership and finish/release semantics.
    with store.transaction():
        sql="""SELECT item FROM work_queue WHERE eval_id=? AND done=0
               AND (shard_id IS NULL OR shard_id=?)"""
        args=[eval_id,shard_id]
        if order=='shard':
            sql+=' AND item % ? = ?'
            args.extend([num_shards,shard_id])
        sql+=' ORDER BY (shard_id IS NULL),item LIMIT 1'
        row=store._conn.execute(sql,args).fetchone()
        if not row:return None
        store._conn.execute('UPDATE work_queue SET shard_id=? WHERE eval_id=? AND item=?',
                            (shard_id,eval_id,row[0]))
        return row[0]

def queue_order(jobs,n,order):
    if order!='dynamic':return list(jobs)
    # Populate contiguous native home blocks in rounds. Native claim can steal
    # work after the home block drains. See RecordingStore.claim.
    blocks=[[] for _ in range(n)]
    sizes=[0]*n
    for i in range(len(jobs)):sizes[i*n//len(jobs)]+=1
    it=iter(jobs)
    for row in range(max(sizes)):
        for group,size in zip(blocks,sizes):
            if row<size:group.append(next(it))
    return [j for group in blocks for j in group]

class CutoffRunner(Orchestrator):
    """A claim-time guard on this process's native RecordingStore only."""
    order='dynamic'
    async def _run_benchmark(self,cfg):
        store=self._store
        claim=store.claim
        def guarded(*args):
            if stopping(self._output_dir,self.deadline):
                print('stop dispatch',time.time(),flush=True)
                return None
            item=claim(*args) if self.order=='dynamic' else ordered_claim(store,self.order,*args)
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
    runner.order=launch['order']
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
    from r03_infer import STUDENT,STATS,JOINT,VAE
    gpu,egl=device_mapping()
    files=[Path(__file__).resolve(),Path(__file__).with_name('r03_infer.py')]
    files.extend(Path('loopskip/wam')/(x+'.py') for x in ('batched','harness','eval_libero','policy','model','router','rendering'))
    package=Path(vla_eval.__file__).parent
    files.extend(package/p for p in ('orchestrator.py','recording.py','model_servers/predict.py'))
    return dict(sources={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        weights={str(f.resolve()):[f.stat().st_size,f.stat().st_mtime_ns] for f in (STUDENT,JOINT,STATS,VAE)},
        torch=str(torch.__version__),threads=torch.get_num_threads(),harness=vla_eval.__version__,
        device='cuda:0',gpu_id=int(gpu),egl_id=int(egl),precision='BF16',seed=42,settling=30,H=H,E=E,N=N,
        ema=True,update=4340,fixed_noise=True,random_seed=161203,reuse_assets=os.getenv('WAM_REUSE_ASSETS')=='1',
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
    n=cli.shards if cli.shards is not None else plan.get('shards',4)
    settings=dict(jobs=jobs,shards=n,order=cli.order or plan.get('order','dynamic'),
                  reset=cli.reset or plan.get('reset','sequence'),
                  batch=cli.batch if cli.batch is not None else plan.get('batch',min(n,4)),
                  wait_ms=cli.wait_ms if cli.wait_ms is not None else plan.get('wait_ms',15.),**fingerprint())
    n,batch,wait=[settings[k] for k in ('shards','batch','wait_ms')]
    if not (1<=batch<=n and math.isfinite(wait) and wait>=0):raise ValueError('Invalid batch configuration')
    if cli.dry_run:
        print(json.dumps(settings));return
    if sys.flags.optimize:raise RuntimeError('Do not disable validation via -O')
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
        queue=queue_order(jobs,n,settings['order'])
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
    from r03_infer import load_policy
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    gpu_name=torch.cuda.get_device_name(0)
    save(attempt/'device.json',dict(gpu_model=gpu_name,gpu_id=plan['gpu_id'],egl_id=plan['egl_id'],
         capacity_MiB=torch.cuda.get_device_properties(0).total_memory/1048576,unix=time.time()))
    policy=load_policy(device='cuda:0')
    assert (policy.action_horizon,policy.exec_prefix)==(H,E)
    torch.cuda.synchronize(0)
    save(attempt/'loaded.json',dict(unix=time.time(),**peak()))
    set_image_format('raw')
    server=MixedServer(policy,batch,wait,root)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    procs=[]
    with vla_eval.serve_background(server,host='127.0.0.1',port=0,ready_timeout=120) as handle:
        config=dict(server=dict(url=handle.url,timeout=600),output_dir=str(root),tracking=dict(report_to='none'),
            render='gpu',benchmarks=[dict(benchmark='r03_bench:R03Queue',mode='sync',episodes_per_task=1,max_steps=700,
                params=dict(jobs=plan['queue'],out=str(root),reset_mode=plan['reset']),recording=dict(record_step=True,record_video=False))])
        path=attempt/'launch.json'
        save(path,dict(config=config,eval_id=plan['eval_id'],deadline=deadline,shards=n,order=plan['order'],ready=time.time()))
        for i in range(n):
            with (attempt/f'shard{i}.log').open('x') as log:
                proc=subprocess.Popen([sys.executable,'-u','-m','r03_bench','--name',cli.name,
                    '--worker',str(i),'--launch',str(path)],env=env,stdout=log,stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),))
                procs.append(proc)
        save(attempt/'children.json',[p.pid for p in procs])
        codes=[p.wait() for p in procs]
    save(attempt/'exit.json',dict(codes=codes,end=time.time(),**peak()))
    from bench_records import export
    summary=export(root)
    print(json.dumps(summary),flush=True)
    if any(codes) or summary['quarantined'] or (summary['missing'] and not stopping(root,deadline)):sys.exit(2)

if __name__=='__main__':
    if cli.worker is not None:child(cli.launch,cli.worker)
    else:launch(cli)

