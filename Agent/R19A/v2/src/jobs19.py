"""One supervisor per lease. A worker is never replaced while it or any descendant lives."""
from base19 import *
import sys,fcntl,ctypes,traceback,signal
from resources19 import snapshot,lease,eligible,memory
import dev200,pressure19,parallel19,admission19,contextlib
CONTROL=A/'control'
def locked_job(job):
    if job['domain']=='robotwin' and job['stage']=='score':return dev200.shard_key(job)
    return '-'.join(str(job.get(x,'')) for x in ('domain','stage','case','cell','start'))
def running():
    jobs=[]
    for p in (CONTROL/'running').glob('*.json'):
        j=read(p)
        try:
            if Path('/proc',str(j['pid']),'stat').read_text().rsplit(')',1)[1].split()[19]==j['birth']:
                jobs.append(j)
        except FileNotFoundError:pass
    return jobs

def worker_cmd(j):
    d=j['domain'];s=j['stage']
    check(d in TOTAL and s in ('score','timing','gate','expert','probe','placement'),'v2 scope')
    if j.get('init_probe'):
        check(d=='robocasa_gr1' and s=='gate','reset diagnostic scope')
        args=['src/initprobe19.py']
    elif s=='timing':args=['latency/bench19.py',d]
    elif s=='score' and d=='robocasa_gr1' and len(j.get('items',[]))>1:
        args=['src/lanes19.py',canon(j)]
    elif s=='placement' or j.get('resident'):
        check(d=='robocasa_gr1' and s in ('placement','score'),'placement scope')
        args=['src/resident19.py',canon(j)]
    elif s=='probe':args=['robotwin/gpu_probe.py','--gpu',str(j['gpu']),'--mode',j['mode']]
    elif s=='expert':
        check(d=='robotwin' and not (TW/'READY.json').exists(),'already frozen')
        if 'cell' in j:args=['robotwin/expert_parallel19.py','--gpu',str(j['gpu']),'--cell',str(j['cell'])]
        else:args=['robotwin/expert.py','--gpu',str(j['gpu']),'--cells',str(j.get('cells',1))]
    elif s=='gate' and j.get('recover_device'):args=['src/migrate19.py',canon(j)]
    else:args=['src/request19.py',canon(j)]
    return [sys.executable,'-Bu',*args]
def classify(code,text):
    lower=text.lower()
    # The native child reports the cause before closing its socket. An outer EOF
    # must not turn a changed scene or invalid deployment into a retry.
    integrity=('drift','mismatch','changed signed','changed initial','initial state changed','first frame changed',
               'observation signature','unlisted candidate','different archived input','immutable file',
               'replay differs','changed dev200','cross-request','missing fresh','unapproved','invalid scene',
               'changed fp32','render nondeterminism','checksum','unexpected simulator','permissionerror')
    if any(x in lower for x in integrity):return False,'integrity'
    transient=('out of memory','cuda error: device','no space left','connection reset by peer','simulator exited -9',
               'resource temporarily unavailable','broken pipe','eoferror','timeouterror','timeoutexpired')
    if code in (75,-9,-15,137,143) or any(x in lower for x in transient):return True,'infrastructure'
    return False,'review'
def committed(j):
    d=j['domain']
    if j['stage']=='expert':return len(list((TW/'screen').glob('*.json')))
    if j['stage']=='score':
        return sum((A/'results'/d/item['case']/'rows'/f"{item['cell']:03}-{i:03}.json").exists()
                   for item in j.get('items',[j]) for i in range(item['start'],item['stop']))
    return None
def child_memory(g,worker):
    total=0
    for x in g['jobs']:
        if x['owner']!='R19A' and x['pid']!=worker:continue
        q=x['pid']
        try:
            for _ in range(32):
                if q in (worker,os.getpid()):
                    total+=int(x['memory'].split()[0])
                    break
                if q<=1:break
                q=int(Path('/proc',str(q),'stat').read_text().rsplit(')',1)[1].split()[1])
        except (OSError,IndexError,ValueError):continue
    return total
def supervise(job,dev):
    if (CONTROL/'FRESH_REQUEST.json').exists() and not job.get('init_probe'):raise BlockingIOError('old campaign draining')
    if job['domain']!='robocasa_gr1':raise BlockingIOError('RoboTwin paused by user')
    if job['domain']=='robotwin' and job['stage'] not in ('expert','probe'):dev200.envelope(job)
    key=locked_job(job)
    device=read(R13/'checks/devices.json')[dev['id']]
    check(device['uuid']==dev['uuid'],'stale UUID')
    fd=(CONTROL/(key+'.lock')).open('a')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sublocks=[]
    if job['domain']=='robocasa_gr1' and job.get('items'):
        check(locked_job(job['items'][0])==key and job['stage']=='score','first worker key')
        for task in sorted(job['items'][1:],key=locked_job):
            sub=(CONTROL/(locked_job(task)+'.lock')).open('a')
            fcntl.flock(sub,fcntl.LOCK_EX|fcntl.LOCK_NB)
            sublocks.append(sub)
    marker=CONTROL/'running'/(key+'.json')
    with contextlib.ExitStack() as life:
        with admission19.transaction():
            fds=life.enter_context(lease([dev],job))
            devices=snapshot()
            fresh=devices[dev['id']]
            if not eligible(fresh,job,True):raise BlockingIOError('device state changed')
            check(ctypes.CDLL(None).prctl(36,1,0,0,0)==0,'subreaper')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev['uuid'],R19A_LEASE=key,BENCH=job['domain'])
            started=time.time()
            name=f"{key}-{time.time_ns()}"
            logpath=A/'logs'/(name+'.log')
            cmd=worker_cmd(job)
            rec=dict(job=job,device=device,pid=os.getpid(),birth=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
                     time=now(),started=started,log=str(logpath),cmd=cmd,borrowed=bool(job.get("borrowed")),admission=fresh)
            try:
                write(marker,rec)
                admission19.publish(running(),devices=devices)
                log(A/'logs/job_events.jsonl',dict(event='launch',**rec))
            except Exception:
                marker.unlink(missing_ok=True)
                raise
        try:
            with logpath.open('a') as lf:
                p=subprocess.Popen(cmd,env=env,pass_fds=(*fds,fd.fileno(),*(z.fileno() for z in sublocks)),stdout=lf,stderr=subprocess.STDOUT)
                rec['worker_pid']=p.pid
                write(marker,rec);print('START',p.pid,flush=True)
                low=fresh['free_mib'];peak=0
                cursor=committed(job)
                while True:
                    try:code=p.wait(timeout=6);break
                    except subprocess.TimeoutExpired:pass
                    try:
                        from devices19 import inventory
                        g=inventory(dev['id'])[dev['id']]
                        low=min(low,g['free_mib'])
                        used=child_memory(g,p.pid)
                        peak=max(peak,used)
                        new=committed(job)
                        rec.update(min_free_mib=low,peak_mib=peak,heartbeat=now(),observed_commits=new)
                        if new!=cursor:rec['last_commit_observed']=now()
                        write(marker,rec)
                        if new!=cursor:
                            cursor=new
                            (CONTROL/'wake').touch()
                    except Exception:traceback.print_exc()
            while True:
                try:os.wait()
                except ChildProcessError:break
            rec.update(finished=now(),stop=time.time(),code=code)
            if job['stage']=='probe':(CONTROL/'probe_requested').unlink(missing_ok=True)
            if not code:pressure19.feedback(rec)
            if code:
                text=logpath.read_text(errors='replace')[-6000:]
                retry,category=classify(code,text)
                rec.update(error_tail=text,retryable=retry,failure_category=category)
                if category!='integrity' and pressure19.feedback(rec):
                    rec['retryable']=retry=True
                    rec['infrastructure']='cuda_memory_pressure'
                write(A/'control/incidents'/(name+'.json'),rec)
                if not retry:
                    write(A/'control/blocked'/(job['domain']+'-'+job['stage']+'.json'),rec)
                    if category=='integrity' and job['stage'] not in ('timing','placement'):
                        write(A/'control/blocked'/(job['domain']+'-integrity.json'),rec)
            try:parallel19.feedback(rec)
            except Exception:
                log(A/'logs/tuning_errors.jsonl',dict(time=now(),error=traceback.format_exc(),worker=p.pid))
            write(CONTROL/'history'/(name+'.json'),rec,seal=True)
            log(A/'logs/job_events.jsonl',dict(event='finished',**rec))
        finally:
            marker.unlink(missing_ok=True)
            (CONTROL/'wake').touch()
def spawn(j,d):
    with (A/'logs/leases.log').open('a') as f:
        p=subprocess.Popen([sys.executable,'-Bu',str(A/'src/jobs19.py'),canon(j),canon(d)],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=f,start_new_session=True,text=True)
        msg=p.stdout.readline()
        p.stdout.close()
        if not msg:return False
        check(msg.startswith('START '),'supervision')
        return True
if __name__=='__main__':
    try:supervise(json.loads(sys.argv[1]),json.loads(sys.argv[2]))
    except BlockingIOError as e:print(now(),'deferred',str(e),file=sys.stderr)
