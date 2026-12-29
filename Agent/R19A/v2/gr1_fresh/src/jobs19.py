"""One supervisor per lease. A worker is never replaced while it or any descendant lives."""
from base19 import *
import sys,fcntl,ctypes,traceback,signal
from resources19 import snapshot,lease,eligible,memory
import dev200,pressure19,parallel19,admission19,contextlib
CONTROL=A/'control'
def locked_job(job):
    if job['stage']=='text' and job.get('endpoint')=='second':return 'robocasa_gr1-text-second'
    if job['domain']=='robotwin' and job['stage']=='score':return dev200.shard_key(job)
    return '-'.join(str(job.get(x,'')) for x in ('domain','stage','case','cell','start'))
def running():
    jobs=[]
    for p in SHARED_RUN.glob('*.json'):
        try:j=read(p)
        except FileNotFoundError:continue
        try:
            if Path('/proc',str(j['pid']),'stat').read_text().rsplit(')',1)[1].split()[19]==j['birth']:
                jobs.append(j)
        except FileNotFoundError:pass
    return jobs

def worker_cmd(j):
    d=j['domain'];s=j['stage']
    check(d=='robocasa_gr1' and s in ('text','score','placement','timing','pilot','textbench'),'GR1 scope')
    if j.get('contact_only'):
        check(s=='pilot','no contact scoring')
        args=['src/contact_probe19.py',canon(j)]
    elif s=='timing':args=['latency/bench19.py',d]
    elif s=='placement':args=['src/resident19.py',canon(j)]
    elif s=='textbench' or j.get('graphtext'):args=['src/graphtext19.py',canon(j)]
    elif s=='text':args=['src/textserver19.py',canon(j)]
    else:args=['src/engine19.py',canon(j)]
    if j.get('endpoint')=='second':args=['src/pool_entry19.py',*args]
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
               'resource temporarily unavailable','broken pipe','eoferror','timeouterror','timeoutexpired','t5 service changed','t5 service restarted','t5 service unavailable','connectionrefusederror','connectionreseterror','short t5 frame')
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
    if not (PARENT/'control/FRESH_ACTIVE.json').is_file():raise BlockingIOError('pending fresh activation')
    if job['domain']!='robocasa_gr1':raise BlockingIOError('RoboTwin paused by user')

    if job['stage']=='score':
        check(job['release']==sig(parallel19.release()),'release proof missing')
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
    (CONTROL/'drain'/key).unlink(missing_ok=True)
    marker=SHARED_RUN/(key+'.json')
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
            rec=dict(job=job,device=device,campaign="gr1_fresh",pid=os.getpid(),birth=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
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
                            (PARENT/'control/wake').touch()
                    except Exception:traceback.print_exc()
            while True:
                try:os.wait()
                except ChildProcessError:break
            rec.update(finished=now(),stop=time.time(),code=code)
            if job['stage']=='textbench':
                log(A/'logs/graph_attempts.jsonl',dict(time=now(),uid=dev['uuid'],code=code,log=str(logpath)))
            if not code:pressure19.feedback(rec)
            if code:
                text=logpath.read_text(errors='replace')[-6000:]
                retry,category=classify(code,text)
                rec.update(error_tail=text,retryable=retry,failure_category=category)
                if category!='integrity' and pressure19.feedback(rec):
                    rec['retryable']=retry=True
                    rec['infrastructure']='cuda_memory_pressure'
                write(A/'control/incidents'/(name+'.json'),rec)
                if job.get('graphtext') and job['stage']=='text' and not any(q.startswith('T5_READY ') for q in logpath.read_text(errors='replace').splitlines()):
                    write(CONTROL/'graphtext_disabled.json',dict(log=str(logpath),time=now()))
                    retry=True
                if not retry and job['stage']!='textbench' and not (job['stage']=='text' and job.get('endpoint')=='second'):
                    write(A/'control/blocked'/(job['domain']+'-'+job['stage']+'.json'),rec)
                    if category=='integrity' and job['stage']=='score':
                        write(A/'control/blocked'/(job['domain']+'-integrity.json'),rec)
            try:parallel19.feedback(rec)
            except Exception:
                log(A/'logs/tuning_errors.jsonl',dict(time=now(),error=traceback.format_exc(),worker=p.pid))
            write(CONTROL/'history'/(name+'.json'),rec,seal=True)
            log(A/'logs/job_events.jsonl',dict(event='finished',**rec))
        finally:
            marker.unlink(missing_ok=True)
            (PARENT/'control/wake').touch()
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
