"""One inherited task lease, shared GPU memory, local subreaper for all process descendants."""
from resource19 import *
import ctypes,signal
def command(d,k,dev,args,port):
    py=[sys.executable,'-u','-B']
    if k=='train':
        if len(dev)>1:py+=['-m','torch.distributed.run','--nnodes=1',f'--nproc-per-node={len(dev)}',f'--master-port={port}','--max-restarts=0']
        return py+['src/profile19.py']
    if d=='robocasa_gr1' and k in ('ahead','fill'):
        reuse=maybe(CONTROL/'latent.json',{})
        if (k in reuse.get('roles',[]) and not (CONTROL/'latent_failed.json').exists()
            and reuse.get('source')==sha(B/'src/latent19.py') and reuse.get('store')==sha(B/'src/frame_store19.py')):
            return py+['src/latent19.py',k]
        policy=maybe(CONTROL/'vae_graph.json',{})
        if (k in policy.get('roles',[]) and policy.get('source')==sha(B/'src/vae19.py')
            and not (CONTROL/'vae_graph_failed.json').exists()):
            return py+['src/vae19.py',k]
    if k=='ahead':return py+['src/train19.py','ahead']
    if k=='fill':return py+['src/fill19.py']
    if k=='text':return py+['src/extra19.py',*args]
    if k in ('merge','reload'):return py+['src/export19.py',k]
    if k=='repair':return py+['src/audit19.py','repair']
    if k=='audit':return py+['src/audit19.py','final']
    if k=='decode':
        check=B/d/'checks/ordered_reader.json'
        record=maybe(check,{})
        if (d=='robocasa_gr1' and record.get('status')=='PASS' and
            record.get('identity',{}).get('adapter')==sha(B/'src/decode19.py')):
            cfg=maybe(CONTROL/'cpu_reader_replacement.json',{})
            if (cfg.get('enabled') and cfg.get('source')==sha(B/'src/rgb_reader19.py')
                and cfg.get('proof')==sha(B/d/'checks/raw_cache19.json')):
                pair=maybe(CONTROL/'pair_reader.json',{})
                if (pair.get('source')==sha(B/'src/pair_reader19.py')
                    and not (CONTROL/'pair_reader_failed.json').exists()):
                    return py+['src/pair_reader19.py']
                return py+['src/rgb_reader19.py']
            return py+['src/decode19.py']
        return py+['src/data19.py']
    raise ValueError(k)
def release(d,k,reason):
    if k in ('text','train','ahead','fill'):
        write(B/d/'run'/('release' if k=='train' else k+'.release'),dict(requested=stamp(),reason=reason))
def execute(d,k,dev,args,key):
    if d not in DOMAINS or (CONTROL/(d+'.paused.json')).exists():raise SystemExit('disabled domain')
    assert d in DOMAINS and (bool(dev)==(k in ('train','text','ahead','fill')))
    assert ctypes.CDLL(None).prctl(36,1,0,0,0)==0
    active=CONTROL/(key+'.active')
    path=B/d/'run';logs=B/d/'logs'
    with locked(CONTROL/(key+'.lock'),False) as task:
        job='R19Bv2-'+key+'-'+str(time.time_ns())
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        cmd=command(d,k,dev,args,port)
        ev=dict(env(d),CUDA_VISIBLE_DEVICES=','.join(g['uuid'] for g in dev),R19_JOB=job,
            MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),NCCL_SOCKET_IFNAME='lo',NCCL_IB_DISABLE='1',
            R13B_LIMIT=str(min(12000,floor_mib(k,args,d)-2100)),R19B_GPU_LOCK_FD=str(task.fileno()),R19B_DEVICE_POLICY=POLICY)
        launch=time.time();output=logs/(job+'.log')
        rec=dict(job=job,domain=d,kind=k,args=args,supervisor=os.getpid(),start=stamp(),since=launch,port=port,cmd=cmd,
              devices=dev,log=str(output),gpu_hours=0,device_policy=POLICY,task_lease=str(CONTROL/(key+'.lock')),limit_mib=int(ev['R13B_LIMIT']))
        with output.open('x') as stream:
            from share19 import admission
            with admission(dev) if dev else contextlib.nullcontext():
                if dev:
                    rec['headroom_at_start']=recheck(dev,d,k,args)
                    (path/('release' if k=='train' else k+'.release')).unlink(missing_ok=True)
                child=subprocess.Popen(cmd,cwd=B,env=ev,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                      pass_fds=(task.fileno(),),start_new_session=True)
                rec['pid']=child.pid
                write(active,rec)
            low={}
            try:
                print(stamp(),job,child.pid,dev,flush=True)
                signal.signal(signal.SIGTERM,lambda *a:release(d,k,'supervisor termination requested'))
                while child.poll() is None:
                    try:child.wait(timeout=10);break
                    except subprocess.TimeoutExpired:pass
                    if not dev:continue
                    try:
                        rows=live()
                        rec['heartbeat']=stamp()
                        rec['gpu_hours']=(time.time()-launch)*len(dev)/3600
                        rec['gpu']=[rows[g['id']] for g in dev]
                        for g in rec['gpu']:
                            used=own_mib(g,rec)
                            rec['peak_mib']=max(rec.get('peak_mib',0),used)
                        write(active,rec)
                        for g in rec['gpu']:
                            i=g['id']
                            low[i]=low.get(i,0)+1 if g['free_mib']<1750 else 0
                            if pressure(g,rec,low[i]):
                                release(d,k,f"low GPU memory on {i}, {g['free_mib']} MiB free")
                        if k in ('ahead','fill') and not owner(path/'formal.lock',held()):
                            # /proc/locks may change across reads while other jobs
                            # acquire or release unrelated locks on this host.
                            for _ in range(3):
                                time.sleep(.1)
                                if owner(path/'formal.lock',held()):break
                            else:release(d,k,'training not running')
                    except Exception:traceback.print_exc()
            finally:
                rc=child.wait()
                while True:
                    try:os.waitpid(-1,0)
                    except ChildProcessError:break
                dt=time.time()-launch
                rec.update(end=stamp(),end_time=time.time(),seconds=dt,rc=rc,gpu_hours=dt*len(dev)/3600)
                if rc:
                    tail=output.read_text(errors='replace')[-32000:]
                    rec['oom']='out of memory' in tail.lower() or 'OutOfMemoryError' in tail
                    rec['tail']=tail[-1800:]
                log(logs/'jobs.jsonl',rec);write(path/(k+'.last.json'),rec)
                active.unlink(missing_ok=True)
                print(stamp(),job,'exit',rc,flush=True)
        return rc
if __name__=='__main__':
    d,k,raw,*args=sys.argv[1:]
    try:sys.exit(execute(d,k,json.loads(raw),args,d+'-'+k))
    except BlockingIOError as exc:print(stamp(),d,k,exc);sys.exit(75)
