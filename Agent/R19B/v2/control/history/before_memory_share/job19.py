"""One task lease, inherited GPU leases, local subreaper for all process descendants."""
from resource19 import *
import ctypes,signal
def command(d,k,dev,args,port):
    py=[sys.executable,'-u','-B']
    if k=='train':
        if len(dev)>1:py+=['-m','torch.distributed.run','--nnodes=1',f'--nproc-per-node={len(dev)}',f'--master-port={port}','--max-restarts=0']
        return py+['src/train19.py']
    if k=='ahead':return py+['src/train19.py','ahead']
    if k=='text':return py+['src/extra19.py',*args]
    if k in ('merge','reload'):return py+['src/export19.py',k]
    if k=='repair':return py+['src/audit19.py','repair']
    if k=='audit':return py+['src/audit19.py','final']
    if k=='decode':return py+['src/data19.py']
    raise ValueError(k)
def release(d,k,reason):
    if k in ('text','train','ahead'):
        write(B/d/'run'/('release' if k=='train' else k+'.release'),dict(requested=stamp(),reason=reason))
def execute(d,k,dev,args,key):
    assert d in DOMAINS and (bool(dev)==(k in ('train','text','ahead')))
    assert ctypes.CDLL(None).prctl(36,1,0,0,0)==0
    active=CONTROL/(key+'.active')
    path=B/d/'run';logs=B/d/'logs'
    with locked(CONTROL/(key+'.lock'),False) as task,lease(dev,floor_mib(k,args,d)) as fds:
        job='R19Bv2-'+key+'-'+str(time.time_ns())
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        cmd=command(d,k,dev,args,port)
        ev=dict(env(d),CUDA_VISIBLE_DEVICES=','.join(g['uuid'] for g in dev),R19_JOB=job,
            MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),NCCL_SOCKET_IFNAME='lo',NCCL_IB_DISABLE='1',
            R13B_LIMIT=str(min(12000,floor_mib(k,args,d)-2100)),R19B_GPU_LOCK_FD=str(fds[0]) if fds else '')
        if k in ('train','text','ahead'):(path/('release' if k=='train' else k+'.release')).unlink(missing_ok=True)
        launch=time.time();output=logs/(job+'.log')
        rec=dict(job=job,domain=d,kind=k,args=args,supervisor=os.getpid(),start=stamp(),since=launch,port=port,cmd=cmd,
              devices=dev,log=str(output),gpu_hours=0)
        with output.open('x') as stream:
            child=subprocess.Popen(cmd,cwd=B,env=ev,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                  pass_fds=(*fds,task.fileno()),start_new_session=True)
            rec['pid']=child.pid
            try:
                write(active,rec)
                print(stamp(),job,child.pid,dev,flush=True)
                signal.signal(signal.SIGTERM,lambda *a:release(d,k,'supervisor termination requested'))
                while child.poll() is None:
                    try:child.wait(timeout=14);break
                    except subprocess.TimeoutExpired:pass
                    if not dev:continue
                    try:
                        rows=live()
                        rec['heartbeat']=stamp()
                        rec['gpu_hours']=(time.time()-launch)*len(dev)/3600
                        rec['gpu']=[rows[g['id']] for g in dev]
                        for g in rec['gpu']:
                            used=sum(int(z['memory'].split()[0]) for z in g['processes'] if z['owner']=='R19B')
                            rec['peak_mib']=max(rec.get('peak_mib',0),used)
                        write(active,rec)
                        for g in rec['gpu']:
                            if g['r13'] or g['reserved'] or g['free_mib']<2100 or any(z['owner']=='R19A' for z in g['processes']):
                                release(d,k,'higher priority process on GPU '+str(g['id']))
                        if k=='ahead' and not owner(path/'formal.lock',held()):release(d,k,'training not running')
                    except Exception:traceback.print_exc()
            finally:
                rc=child.wait()
                while True:
                    try:os.waitpid(-1,0)
                    except ChildProcessError:break
                dt=time.time()-launch
                rec.update(end=stamp(),end_time=time.time(),seconds=dt,rc=rc,gpu_hours=dt*len(dev)/3600)
                if rc:rec['tail']=output.read_text(errors='replace')[-1800:]
                log(logs/'jobs.jsonl',rec);write(path/(k+'.last.json'),rec)
                active.unlink(missing_ok=True)
                print(stamp(),job,'exit',rc,flush=True)
        return rc
if __name__=='__main__':
    d,k,raw,*args=sys.argv[1:]
    try:sys.exit(execute(d,k,json.loads(raw),args,d+'-'+k))
    except BlockingIOError as exc:print(stamp(),d,k,exc);sys.exit(75)
