"""Task sharding and crash-safe trace export. The resident WAMServer, WAMBenchmark,
action conversion, batched dispatch and task scoring are from the original project."""
from pathlib import Path
import json,os,sys,sqlite3,time,fcntl,hashlib,traceback,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
R=Path(__file__).resolve().parent
BASE=R/'recordings'
def read(p):return json.loads(p.read_text())
def save(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(p)
def emit(event,**data):
    row=dict(event=event,t=time.time(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),pid=os.getpid(),**data)
    with (R/'raw/events.jsonl').open('a') as f: print(json.dumps(row,allow_nan=False),file=f)
    print('EVENT',row,flush=True)
def db_name(d,ev_id):return d/('recording-'+ev_id+'.sqlite')
def rows(d,ev_id):
    p=db_name(d,ev_id)
    if not p.exists():return {},[]
    conn=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True,timeout=30)
    conn.row_factory=sqlite3.Row
    try:
        if not conn.execute("select 1 from sqlite_master where name='episode_results'").fetchall():return {},[]
        ok={};err=[]
        for r in conn.execute('select * from episode_results order by rowid'):
            r=dict(r);idx=r['episode_id']
            if r['status']=='error':
                err.append(r);continue
            assert r['status'] in ['success','fail'] and idx not in ok and idx in range(50)
            assert not r['failure_reason'] and (r['status']=='success')==json.loads(r['metrics'])['success']
            ok[idx]=r
        return ok,err
    finally:conn.close()
def directory(name,s,t):return BASE/name/s/f'task{t:02d}'
def taskfile(name,s,t):return R/'results'/name/s/f'task{t:02d}.json'
def acquire(p,nb=True):
    p.parent.mkdir(parents=True,exist_ok=True)
    f=p.open('a+')
    try:fcntl.flock(f,fcntl.LOCK_EX|(fcntl.LOCK_NB if nb else 0))
    except BlockingIOError:
        f.close();return
    return f
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def plan(name):
    p=R/'plans'/(name+'.json')
    assert sha(p)==dict(line.strip().split() for line in (R/'raw/plan.sha256').read_text().splitlines())[name]
    return read(p)
def db_counts(name):
    return [len(r) for t in plan(name)['tasks'] for r in [rows(directory(name,t['suite'],t['task']),t['eval_id'])[0]]]
def take(name,candidates,tried):
    # A lease remains held by this parent while an independent child owns client.lock.
    for job in candidates:
        s=job['suite'];t=job['task'];uid=job['eval_id'];d=directory(name,s,t)
        if uid in tried or taskfile(name,s,t).exists():continue
        lock=acquire(d/'task.lock')
        if not lock:continue
        active=acquire(d/'client.lock')
        if not active:lock.close();continue
        active.close()
        if taskfile(name,s,t).exists():lock.close();continue
        tried.add(uid)
        emit('assign',name=name,suite=s,task=t,eval_id=uid)
        return lock,job
def client(name,job,url,chunk):
    from devices import import_rendering
    import_rendering()
    from vla_eval.protocol.numpy_codec import set_image_format
    from vla_eval.orchestrator import Orchestrator
    from vla_eval.results.export import export_eval
    import anyio
    from fullbench import ResumeBenchmark
    s,t,uid=job['suite'],job['task'],job['eval_id']
    d=directory(name,s,t)
    hold=acquire(d/'client.lock');assert hold
    done,errors=rows(d,uid)
    emit('client_start',name=name,suite=s,task=t,eval_id=uid,done=len(done),errors=len(errors))
    def run():
        class Queue(Orchestrator):
            async def _run_benchmark(self,cfg):
                store=self._store
                seed=store.seed_queue
                def restore(bid,items):
                    seed(bid,items)
                    for i in done:store.finish(bid,i)
                    retry={(bid,x['episode_id']) for x in errors if x['episode_id'] not in done}
                    if retry:store.release(list(retry))
                store.seed_queue=restore
                return await super()._run_benchmark(cfg)
        set_image_format('raw')
        limit=job['max_steps']
        params=dict(suite=s,task_id=t,seed=42,prefix=chunk,fast_render=True,max_steps=limit,videos=0,video_root=str(d/'videos'))
        config={'server':{'timeout':1500,'url':url},'output_dir':str(d),'benchmarks':[{
            'benchmark':'fullbench:ResumeBenchmark','mode':'sync','subname':f'{s}_task{t:02d}','params':params,
            'episodes_per_task':50,'max_steps':limit,'recording':{'record_step':True,'record_video':False}}]}
        history=d/f'client_{time.time_ns()}.json'
        save(history,dict(config=config,eval_id=uid,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),egl=os.getenv('MUJOCO_EGL_DEVICE_ID'),pid=os.getpid(),begin=time.time()))
        runner=Queue(config,shard_id=0,num_shards=1,eval_id=uid,no_save=False)
        return anyio.run(runner.run)
    if len(done)<50:run()
    ok,err=rows(d,uid)
    if len(ok)!=50:
        raise RuntimeError(f'Recover {s}/{t} ({len(ok)}/50) {str(err[-1:])[:650]}')
    export_eval(d,uid)
    emit('client_done',name=name,suite=s,task=t,eval_id=uid)
    return uid
def finish_task(policy,args,job,name):
    from loopskip.wam import eval_libero as ev
    import vla_eval
    prefix=plan(name)["E"]
    s,t,uid=job['suite'],job['task'],job['eval_id']
    d=directory(name,s,t)
    ok,err=rows(d,uid)
    assert set(ok)==set(range(50))
    eps=[]
    for i in range(50):
        r=ok[i];metrics=json.loads(r['metrics'])
        assert 0<r['steps']<=job['max_steps'] and (metrics['success'] or r['steps']==job['max_steps'])
        records=d/'traces'/(r['eid']+'.jsonl')
        tr=[json.loads(x) for x in records.read_text().splitlines()]
        assert [x['physical_step'] for x in tr]==list(range(0,r['steps'],prefix))
        eps.append(dict(episode=i,seed=args.seed,steps=r['steps'],trace=tr,**metrics))
    prov=dict(task_name=eps[0]['task_name'],framework="vla-evaluation-harness",version=vla_eval.__version__,eval_id=uid,recording=str(d),mode="sync",
              envs_per_gpu=args.envs_per_gpu,max_batch_size=args.max_batch_size,fast_render=True,reused_render_assets=True,timing="batch_wall",
              batch_wait_ms=args.batch_wait_ms,recorded_errors=len(err))
    results=ev.task_statistics(policy,s,t,args,(ok[0]['task_name'],eps,prov))
    results["executed_actions"]=prefix
    assert ev.compatible_task(args,s,t,results)
    path=ev.task_path(args,s,t);assert not path.exists()
    save(path,results)
    emit('task_done',name=name,suite=s,task=t,eval_id=uid,success=results['successes'])
def run(name,pool):
    import torch,vla_eval
    from devices import import_rendering
    import_rendering()
    from vla_eval.protocol.numpy_codec import set_image_format
    from loopskip.wam import eval_libero as ev
    from loopskip.wam.harness import WAMServer
    from loopskip.wam.policy import WAMSkipPolicy
    g=os.environ['R05_GPU']
    pl=plan(name)
    assert all(sha(R/path)==v for path,v in pl['source_files'].items())
    assert all(sha(Path(path))==v for path,v in pl['harness_files'].items())
    assert vla_eval.__version__==pl['harness'] and os.getenv('WAM_EVAL_GRAPHS')=='0'
    args,todo=ev.prepare_run(pl['argv'])
    if not todo:return
    set_image_format('raw')
    from loopskip.wam.model import ACTION_GEAR_SLOTS
    from collections import Counter
    counts=Counter()
    import numpy as np
    calls=[]
    class Server(WAMServer):
        def predict_batch(self,obs_batch,ctx_batch):
            t0=time.time()
            counts.clear();calls.clear()
            outputs=super().predict_batch(obs_batch,ctx_batch)
            expected=Counter()
            for obs,ctx,out in zip(obs_batch,ctx_batch,outputs,strict=True):
                key=self.sessions[ctx.session_id];s,t,i=key
                rec=self.traces[key][-1];assert rec['inference_batch']==len(obs_batch)
                n=pl['N']
                assert len(rec['action_gears'])==n and rec['physical_step']==obs['physical_step']
                if args.mode!='router':
                    assert rec['action_gears']==[int(args.mode)]*n and rec['video_depth']==30 and not rec['video_gate_used']
                assert rec['video_depth']==30 or (rec['video_depth']==12 and max(rec['action_gears'])<=3)
                assert self._get_chunk_size(ctx)==self.chunk_size==pl['E']
                assert out['actions'].shape==(32,7)
                submitted=np.ascontiguousarray(out['actions'][:self.chunk_size],dtype='<f4')
                images=obs['images']
                h=hashlib.blake2b(digest_size=8)
                for k in ('agentview','wrist'):h.update(np.ascontiguousarray(images[k]))
                rec.update(queue_prefix=self.chunk_size,pool_prefix=policy.exec_prefix,
                    submitted_sha256=hashlib.sha256(submitted).hexdigest(),obs_hash=h.hexdigest(),
                    steps_executed=n)
                for gear in rec['action_gears']:
                    expected.update(ACTION_GEAR_SLOTS[gear])
                rec.update(gpu=int(g),batch_call=self.calls,server_pid=os.getpid(),end=time.time())
                d=directory(name,s,t)/'traces'
                d.mkdir(exist_ok=True)
                with (d/(ctx.episode_id+'.jsonl')).open('a') as f:print(json.dumps(rec,allow_nan=False,separators=(',',':')),file=f)
            assert counts==expected and counts[0]==len(obs_batch)*pl['N'], (counts,expected)
            with (R/f"raw/slots_{name}_{os.getpid()}.jsonl").open("a") as lf:
                print(json.dumps([self.calls,len(obs_batch),calls],separators=(',',':')),file=lf)
            if self.calls==1 or self.calls%50==0:
                emit('batch',name=name,calls=self.calls,requests=self.requests,size=len(obs_batch),peak=torch.cuda.max_memory_allocated(0),seconds=time.time()-t0)
            return outputs
    emit('load',name=name)
    torch.cuda.set_device(0)
    stamp=read(R/'raw'/f'smoke_{g}.json')
    assert str(torch.cuda.get_device_properties(0).uuid)==stamp['cuda_uuid']==stamp['gl_uuid'] and stamp['physical']==int(g) and stamp['visible']==os.environ['CUDA_VISIBLE_DEVICES']
    torch.cuda.set_per_process_memory_fraction(.20,0)
    torch.cuda.reset_peak_memory_stats(0)
    policy=WAMSkipPolicy(args.checkpoint,args.dataset_stats,args.vae,args.wan,benchmark='libero',router_path=args.router,
        mode=args.mode,steps=args.steps,video_mode=args.video_mode,decision_mode=args.decision_mode,epsilon=args.epsilon,
        video_threshold=args.video_threshold,cost_lambda=args.cost_lambda,contact_weight=args.contact_weight,gripper_weight=args.gripper_weight,
        oracle_family=args.oracle_family,fixed_noise=True,seed=args.seed,backend=args.backend,device='cuda:0',text_cache=args.text_cache)
    assert (policy.action_horizon,policy.exec_prefix,policy.payload['step'])==(pl['H'],pl['pool_prefix'],pl['step'])
    if pl['mode']=='router':
        assert policy.video_gate is not None and policy.router.family=='joint' and args.mode=='router' and args.video_mode=='auto'
    else:
        assert policy.video_gate is policy.router is args.router is None
        assert args.mode==pl['mode'] and args.video_mode=='full30'
    assert args.seed==42 and args.trials==50 and args.steps==pl['N']
    assert policy.payload["ema_trainable"] and policy.identity=="b1e2b44825b941028bacb659a07b904e"
    assert (policy.epsilon,policy.video_threshold,policy.exec_prefix)==((0.08,0.16),0.12,10)
    assert all(p.dtype==torch.float32 for m in (policy.model.student_action,policy.router,policy.video_gate) if m is not None for p in m.parameters())
    real_slot=policy.model._run_slot
    def counted(mot,index,slot,x,freqs,tmod,mask,keys,values,*args,**kwargs):
        assert index==(slot if slot<3 else slot-18 if slot>=27 else 3+(slot-3)%6)
        assert keys[slot] is not None and values[slot] is not None and len(keys[slot])==len(values[slot])==len(x)
        out=real_slot(mot,index,slot,x,freqs,tmod,mask,keys,values,*args,**kwargs)
        counts[slot]+=len(x)
        calls.append((index,slot,len(x)))
        return out
    policy.model._run_slot=counted
    server=Server(policy,False,args.max_batch_size,args.batch_wait_ms)
    server.chunk_size=pl['E']
    if pl.get('variant'):
        import importlib
        importlib.import_module('variants.'+pl['variant']).install(policy,server,pl)

    assert server.query_graphs is None
    with vla_eval.serve_background(server) as handle:
        emit('serve',name=name,url=handle.url,device=stamp['physical'],student=policy.identity,config=args.run_config)
        pending={};tried=set()
        while True:
            while len(pending)<args.envs_per_gpu:
                choice=take(name,pl['tasks'],tried)
                if not choice:break
                lease,job=choice
                future=pool.submit(client,name,job,handle.url,server.chunk_size)
                pending[future]=lease,job
            if not pending:break
            ready,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in ready:
                lease,job=pending.pop(future)
                try:
                    assert future.result()==job['eval_id']
                    finish_task(policy,args,job,name)
                except Exception as e:
                    emit('exception',name=name,task=job['task'],suite=job['suite'],error=repr(e)[:1000])
                    traceback.print_exc()
                    if not server.calls:raise
                finally:lease.close()
    emit('released',name=name,peak=torch.cuda.max_memory_allocated(0),calls=server.calls,requests=server.requests)
def main():
    g=os.environ['R05_GPU']
    assert g in '0123456' and len(g)==1
    hold=acquire(R/'raw'/('resident_'+g+'.lock'));assert hold
    ctx=mp.get_context('spawn')
    with ProcessPoolExecutor(4,mp_context=ctx) as pool:
        for name in sys.argv[1:]:
            assert plan(name)['name']==name
            run(name,pool)
            import torch,gc
            gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
