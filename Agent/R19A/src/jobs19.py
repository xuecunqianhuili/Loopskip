if __name__=='__main__' and __import__('pathlib').Path(__file__).resolve().parents[1].joinpath('v2/control/scope.json').exists():
    raise SystemExit('R19A v1 retired. Use v2/reproduce_commands.sh resume')
"""One supervisor per lease. A worker is never replaced while it or any descendant lives."""
from base19 import *
import sys,fcntl,ctypes,traceback,signal
from resources19 import snapshot,lease
import dev200
CONTROL=A/'control'
def locked_job(job):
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

def eligible(dev,j,holding=False):
    uid=dev['uuid']
    other=[s for s in dev['locks'] if not (holding and s.split()[0]==str(os.getpid()) and s.endswith(uid+'.lock'))]
    if other or dev.get('reserved') or dev['util']!=0:return False
    if j['domain']=='robocasa_gr1' and dev['id']==2:return False
    if dev['jobs'] or dev['used_mib']>=256:return False
    return True
def worker_cmd(j):
    d=j['domain'];s=j['stage']
    if s=='timing':args=['latency/bench19.py',d]
    elif d=='libero':
        if s=='gate':args=['src/libgate.py']
        else:args=['libero/worker.py','--case',j['case'],'--start',str(j['start']),'--stop',str(j['stop'])]
    else:args=['src/episodes19.py',canon(j)]
    if d=='libero':
        return ['bash','-c','source ./libero/env.sh; exec "$EASY" -Bu "$@"','libero',*args]
    return [sys.executable,'-Bu',*args]
def supervise(job,dev):
    if job['domain']=='robotwin':dev200.envelope(job)
    key=locked_job(job)
    device=read(R13/'checks/devices.json')[dev['id']]
    check(device['uuid']==dev['uuid'],'stale UUID')
    fd=(CONTROL/(key+'.lock')).open('a')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    marker=CONTROL/'running'/(key+'.json')
    with dev200.quota(job) as slot,lease([dev]) as fds:
        fresh=snapshot()[dev['id']]
        if not eligible(fresh,job,True):raise BlockingIOError('device state changed')
        if job['domain']=='robotwin' and dev200.peer_services():raise BlockingIOError('other RoboTwin service')
        check(ctypes.CDLL(None).prctl(36,1,0,0,0)==0,'subreaper')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev['uuid'],R19A_LEASE=key,**({'BENCH':job['domain']} if job['domain']!='libero' else {}))
        started=time.time()
        name=f"{key}-{time.time_ns()}"
        logpath=A/'logs'/(name+'.log')
        cmd=worker_cmd(job)
        rec=dict(job=job,device=device,pid=os.getpid(),birth=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
                 time=now(),started=started,log=str(logpath),cmd=cmd,borrowed=dev['id']<6,admission=fresh)
        write(marker,rec);log(A/'logs/job_events.jsonl',dict(event='launch',**rec))
        try:
            with logpath.open('a') as lf:
                p=subprocess.Popen(cmd,env=env,pass_fds=(*slot,*fds,fd.fileno()),stdout=lf,stderr=subprocess.STDOUT)
                rec['worker_pid']=p.pid
                write(marker,rec);print('START',p.pid,flush=True)
                code=p.wait()
            while True:
                try:os.wait()
                except ChildProcessError:break
            rec.update(finished=now(),stop=time.time(),code=code)
            if code:
                text=logpath.read_text(errors='replace')[-6000:]
                retry=code in (75,-9,-15,137,143) or any(x in text.lower() for x in ['out of memory','cuda error: device','no space left','connection reset by peer','simulator exited -9','resource temporarily unavailable','broken pipe','eoferror','timeouterror','timeoutexpired'])
                rec.update(error_tail=text,retryable=retry)
                write(A/'control/incidents'/(name+'.json'),rec)
                if not retry:write(A/'control/blocked'/(job['domain']+'-'+job['stage']+'.json'),rec)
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
