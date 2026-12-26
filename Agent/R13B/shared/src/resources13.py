from common13 import *
import signal,math,socket
from cursor13 import sync
def belongs(pid,root):
    seen=set()
    try:
        while pid>1 and pid not in seen:
            if pid==root:return True
            seen.add(pid)
            pid=int(Path(f'/proc/{pid}/status').read_text().split('PPid:')[1].split()[0])
    except (OSError,ValueError,IndexError):pass
    return False
@contextlib.contextmanager
def acquire(minimum,maxg=1,ordered=None):
    """No locks in any other experiment. R14C owners stay protected during the active reservation."""
    with contextlib.ExitStack() as locks:
        avail=[g for g in cuda_query() if g['free_mib']>=minimum and not g['r14c']]
        picked=[]
        for g in sorted(avail,key=lambda t:-t['free_mib']):
            if ordered and g['id'] not in ordered:continue
            try:g['lock']=locks.enter_context(locked(OUT/'shared/run'/f"gpu{g['id']}.lock",False))
            except BlockingIOError:continue
            picked.append(g)
            if len(picked)==maxg:break
        if ordered:
            if len(picked)!=len(ordered):picked=[]
            else:picked.sort(key=lambda x:ordered.index(x['id']))
        n=next(n for n in [8,4,2,1,0] if n<=len(picked))
        for extra in picked[n:]:extra["lock"].close()
        yield picked[:n]
def public(dev):
    return [{k:g[k] for k in ('id','uuid','free_mib')} for g in dev]
def port():
    with socket.socket() as x:
        x.bind(('127.0.0.1',0))
        return x.getsockname()[1]
def measured_floor(default=12000):
    jobs=D/'logs/jobs.jsonl'
    if jobs.exists():
        with jobs.open('rb') as f:
            train=[row.get('peak_mib',0) for row in (json.loads(line) for line in f if line.endswith(b'\n')) if row['kind']=='train' and row.get('peak_mib',0)>4000]
        if train:return max(10000,max(train)+2460)
    return default
def runjob(kind,dev,args,*,ddp=False,hard=0):
    name=f'{kind}-{time.time_ns()}'
    path=D/'logs'/(name+'.log')
    portnum=port()
    floor={'text':5400,'textfeed':5400,'frames':6800,'rms':6800,'compare':14200,'clean':14200}.get(kind,12000)
    if kind=='train':floor=measured_floor()
    obs=cuda_query()
    for rank,g in enumerate(dev):
        v=obs[g['id']]
        needed=9000 if rank>0 and kind=='train' and TWIN and (CK/'latest.json').exists() else floor
        if v['uuid']!=g['uuid'] or v['r14c'] or v['free_mib']<needed or (R/'stop').exists():return 75
        g['free_mib']=v['free_mib']
    low=min(g['free_mib'] for g in dev)
    limit=min(hard or 62000,low-max(2100,int(low*.12)))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(g['uuid'] for g in dev),R13B_LIMIT=str(limit),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MASTER_ADDR='127.0.0.1',MASTER_PORT=str(portnum),NCCL_SOCKET_IFNAME='lo',NCCL_IB_DISABLE='1')
    cmd=[sys.executable,'-u']
    if ddp and len(dev)>1:cmd+=['-m','torch.distributed.run','--nnodes=1',f'--nproc-per-node={len(dev)}',f'--master-port={portnum}','--max-restarts=0']
    cmd+=list(map(str,args))
    side=kind=='textfeed'
    release=R/('feed_release' if side else 'release')
    jobpath=R/('sidejob.json' if side else 'job.json')
    release.unlink(missing_ok=True)
    with path.open('x') as log, path.with_suffix('.gpu.jsonl').open('x') as hist:
        child=subprocess.Popen(cmd,cwd=D,env=env,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=tuple(g['lock'].fileno() for g in dev),stdout=log,stderr=subprocess.STDOUT)
        entry=dict(job=name,start=stamp(),kind=kind,pid=child.pid,pgid=child.pid,device=public(dev),port=portnum,cmd=cmd,limit_mib=limit,path=str(path),env={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','HF_HOME','TMPDIR','PYTHONPATH','CUBLAS_WORKSPACE_CONFIG','MASTER_PORT']})
        print(canonical(entry),flush=True)
        write(jobpath,entry); write(R/(name+'.json'),entry,True)
        stop=0;start=time.time();peak=0
        while child.poll() is None:
            try:child.wait(timeout=6);break
            except subprocess.TimeoutExpired:pass
            try:obs=cuda_query()
            except Exception:continue
            for g in dev:
                point=obs[g['id']]
                mine=[]
                for pid,m,label in point['jobs']:
                    try:
                        if belongs(pid,child.pid) and m.isdigit():mine.append(int(m))
                    except ProcessLookupError:pass
                peak=max(peak,sum(mine))
                print(canonical(dict(beijing=stamp(),peak_mib=peak,group_mib=sum(mine),gpu=point)),file=hist,flush=True)
                if point['free_mib']<1600 or point['r14c'] or (R/'stop').exists() or side and any((OUT/b/'run/training_wait').exists() for b in DOMAINS):
                    if not stop:
                        stop=time.time()
                        write(release,dict(time=stamp(),gpu=point,kind=kind))
            if stop and child.poll() is None:
                if kind not in ('train','gates','g4') or time.time()-stop>240:
                    try:os.killpg(child.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
        entry.update(end=stamp(),seconds=time.time()-start,peak_mib=peak,rc=child.returncode,resource_release=bool(stop))
        write(jobpath,entry)
        with (D/'logs/jobs.jsonl').open('a') as f:print(canonical(entry),file=f)
        print('finished',name,child.returncode,peak,stamp())
        if stop or child.returncode==75:return 75
        if kind=='train' and child.returncode==0 and maybe(R/'yield.json',{}).get('job')==name:return 75
        if child.returncode:
            tail=path.read_text(errors='replace')[-1100:]
            print(tail)
            if 'out of memory' in path.read_text(errors='replace').lower():return 76
            raise RuntimeError(f'{kind} failed, rc {child.returncode}, {path}')
        return 0

def prep_loop():
    from pack13 import packet_file,gate_batches,spec
    import numpy as np
    mark=R/'prep.pid';mark.write_text(str(os.getpid()))
    text=read(P/'text.json')
    total=math.ceil(text['size']/128);early=math.ceil(text['gate']/128)
    rmsn=math.ceil(spec()['rms']/128)
    while not (R/'stop').exists():
        info=maybe(R/'text.json',{})
        n=sync()
        if n>=early and (C/'scale.json').exists() and (C/'gate_inputs.json').exists():
            write(R/'prepared.json',dict(time=stamp(),min_text=early,have=n,rms=rmsn))
            return
        ready=lambda k:packet_file(k).with_suffix('.json').exists()
        if n<early:
            args=['text13.py',min(total,early+24)]
            kind='text';minimum=5400
        elif not (C/'scale.json').exists() and ready(-rmsn):
            args=['frames13.py','rms'];kind='rms';minimum=6800
        elif (C/'scale.json').exists() and not (C/'gate_inputs.json').exists() and all(ready(i) for i in gate_batches()):
            args=['frames13.py','gate'];kind='frames';minimum=6800
        elif n<total:
            args=['text13.py',min(total,n+32)];kind='text';minimum=5400
        else:time.sleep(25);continue
        with acquire(minimum) as selected:
            if not selected:
                print(stamp(),'await free GPU',kind,minimum,flush=True)
            else:
                if kind=='text' and selected[0]['free_mib']>=16500:args.append('resident')
                rc=runjob(kind,selected,[S/args[0],*args[1:]])
                if rc==0:continue
        time.sleep(90)
if __name__=='__main__':
    with locked(R/'prep.lock',False):prep_loop()
