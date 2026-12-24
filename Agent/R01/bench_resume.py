"""Reattach the isolated CPU development campaign without replaying task failures."""
import sys,time,os,json,subprocess,fcntl,sqlite3
from pathlib import Path
from bench_query import native,root

def guard(folder):
    if folder.resolve().parent!=root.resolve():
        raise RuntimeError('Expected a single campaign directory')
    lock=(folder/'run.lock').open('r')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Queue is active. No changes made.')
    for pid in Path('/proc').glob('[0-9]*'):
        try:
            cmd=(pid/'cmdline').read_bytes().split(b'\0')
        except (ProcessLookupError,OSError):
            continue
        if (b'r01_bench' in cmd or any(x.endswith(b'bench_resume.py') for x in cmd)) and str(folder).encode() in cmd:
            raise SystemExit(f'Existing child {pid.name}. No changes made.')
    return lock
def recover(name):
    folder=root/name
    lock=guard(folder)
    plan,path,items,rows,errors=native(folder)
    if len(rows)==len(items) and all(item['done'] for item in items):
        print('Queue already complete. No changes made.')
        return
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    import r01_bench as b
    from vla_eval.recording import RecordingStore
    metadata=json.loads((folder/'launch.json').read_text())
    config=metadata['config']
    assert metadata['eval_id']==plan['eval_id'] and metadata['jobs']==plan['jobs']
    assert config['benchmarks'][0]['params']==dict(jobs=plan['jobs'],out=str(folder))
    assert b.vla_eval.__version__==plan['harness'] and b.torch.get_num_threads()==plan['threads']
    subprocess.run(['sha256sum','-c',str(folder/'source.sha256')],check=True)
    args,_=b.ev.prepare_run(plan['cmd'])
    assert args.run_config==plan['run_config'] and args.mode=='4' and args.trials==1
    n=plan['n']
    assert n==args.envs_per_gpu==args.max_batch_size
    stamp=time.time_ns()
    backup=folder/f'before-retry-{stamp}.sqlite'
    src=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    saved=sqlite3.connect(backup)
    src.backup(saved);saved.close();src.close()
    store=RecordingStore(path)
    try:
        for item in items:
            if item['item'] in rows and not item['done']:
                store.finish(item['eval_id'],item['item'])
        # Only missing items and framework errors are eligible.
        store.release([(item['eval_id'],item['item']) for item in items if item['item'] not in rows])
    finally:store.close()
    codes=[]
    if len(rows)!=len(items):
        policy=b.WAMSkipPolicy(args.checkpoint,args.dataset_stats,args.vae,args.wan,device='cpu',mode=args.mode,
            text_cache=args.text_cache,steps=args.steps,video_mode=args.video_mode,seed=args.seed)
        assert policy.payload['ema_trainable'] and (policy.action_horizon,policy.exec_prefix)==(8,8)
        server=b.Timed(policy,False,n,args.batch_wait_ms)
        b.set_image_format('raw')
        server.dest=folder
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with b.vla_eval.serve_background(server,host='127.0.0.1',port=0,ready_timeout=120) as handle:
            config['server']['url']=handle.url
            metadata.update(ready=time.time(),pid=os.getpid())
            manifest=folder/f'resume-{stamp}.json'
            manifest.write_text(json.dumps(metadata,indent=2))
            children=[]
            for k in range(n):
                with (folder/f'shard{k}-resume-{stamp}.log').open('x') as log:
                    children.append(subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),
                                 'child',str(folder),str(manifest),str(k)],env=env,stdout=log,stderr=subprocess.STDOUT))
            codes=[p.wait() for p in children]
    (folder/f'exit-resume-{stamp}.json').write_text(json.dumps(dict(codes=codes,end=time.time())))
    assert not any(codes),codes

def child(folder,manifest,k):
    import r01_bench as b
    metadata=json.loads(Path(manifest).read_text())
    assert Path(folder)==Path(metadata['config']['output_dir'])
    b.set_image_format('raw')
    runner=b.Orchestrator(metadata['config'],shard_id=int(k),num_shards=metadata['n'],
                          eval_id=metadata['eval_id'],no_save=False)
    result,=b.anyio.run(runner.run)
    assert not result.get('partial') and not result.get('num_errors')

if __name__=='__main__':
    if sys.argv[1]=='child': child(*sys.argv[2:])
    else: recover(sys.argv[1])
