"""R15 stage runner. Each managed process owns a new process group, with no supervisor lock."""
import subprocess as sp,sys,os,time,signal,threading,json,contextlib,traceback
from pathlib import Path
from common import read,digest,save
from devices import env_for,MAP
from monitor09 import queued
import collections
procs={}; cooling={}; quarantine=set(); scan_lock=threading.RLock()
def release(name):sup.release(name)
def refresh():
    cards={p.card:dict(pid=p.pid,uuid=MAP[p.card]['visible'],job=p.job,unit=p.unit,log=str(p.path)) for p in list(procs.values()) if p.card is not None}
    sup.update(active=cards,children={p.pid:p.job for p in list(procs.values())})
def scan():
    with scan_lock:
        try:
            lines=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=20)
            dev={}
            for line in lines.splitlines():
                i,u,m,r,t=line.split(', ');g=int(i)
                if g in MAP and MAP[g]['visible']==u:dev[g]=dict(uuid=u,free=int(m),util=int(r),temp=int(t))
            hints=queued()
            sup.log('logs/capacity.jsonl',dict(time=sup.now(),devices=dev,hints=hints,load=os.getloadavg()))
            sup.update(capacity=dev)
            return dev
        except (sp.SubprocessError,OSError,ValueError) as e:
            sup.log('logs/failures.jsonl',dict(time=sup.now(),query=repr(e)));return {}
def ready(dev,need=12800):
    used={p.card for p in list(procs.values())}
    return [g for g in sorted(dev,key=lambda g:(-dev[g]['free'],dev[g]['util'])) if g not in used|quarantine and dev[g]['temp']<82 and dev[g]['free']>=need and cooling.get(g,0)<=time.time()]
def spawn(job,args,g=None,fds=()):
    env=env_for([g]) if g is not None else os.environ.copy()
    file=Path('logs')/(job+'-'+str(time.time_ns())+'.log')
    with file.open('x') as f:
        p=sp.Popen([sys.executable,'-u',*map(str,args)],env=env,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True,pass_fds=fds)
    p.job=job;p.path=file;p.card=g;p.unit='loading';p.t0=time.time();p.last=p.t0;p.size=0
    procs[p.pid]=p
    refresh()
    record=dict(time=sup.now(),unix=p.t0,pid=p.pid,argv=p.args,gpu=g,uuid=env['CUDA_VISIBLE_DEVICES'],log=str(file),job=job)
    print('start',record,flush=True);sup.log('logs/jobs.jsonl',record)
    return p
def finish(p,check=True):
    rc=p.wait()
    procs.pop(p.pid,None);refresh()
    rec=dict(time=sup.now(),unix=time.time(),pid=p.pid,job=p.job,gpu=p.card,rc=rc,elapsed=time.time()-p.t0,log=str(p.path))
    sup.log('logs/jobs.jsonl',rec)
    print('exit',rec,flush=True)
    if rc:
        with p.path.open('rb') as f:
            f.seek(max(0,p.path.stat().st_size-4096));tail=f.read().decode(errors='replace')
        rec['tail']=tail
        sup.log('logs/failures.jsonl',rec);sup.update(last_failure=rec)
        if check:raise RuntimeError(rec)
    return rec
def terminate(p):
    if p.poll() is None and os.getpgid(p.pid)==p.pid:
        with contextlib.suppress(ProcessLookupError):os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(15)
        except sp.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):os.killpg(p.pid,signal.SIGKILL)
    return finish(p,False)
def transient(rec):
    return rec['rc'] in [-9,-15,-11,75,76] or any(s in rec.get('tail','').lower() for s in ('out of memory','egl_bad_alloc','broken pipe','device is busy','egl_not_initialized','connectionreseterror','cuda error: unknown error','cuda-capable device','device is not ready','eoferror','blockingioerror','resource temporarily unavailable'))
def wait_card(detail):
    sup.update(detail=detail+'，等待显存')
    start=time.time()
    while True:
        choices=ready(scan())
        if choices:
            sup.update(detail=detail,wait_s=sup.S['wait_s']+time.time()-start);return choices[0]
        if len(quarantine)==8:raise RuntimeError('all GPU consistency gates failed')
        time.sleep(60)
def run(job,args,gpu=False):
    for i in range(4):
        g=wait_card(job) if gpu else None
        p=spawn(job,args,g)
        while p.poll() is None:
            try:p.wait(15)
            except sp.TimeoutExpired:
                size=p.path.stat().st_size
                if size!=p.size:p.last=time.time();p.size=size
                if time.time()-p.last>1800:
                    print('stalled',job,g,scan(),p.path);terminate(p);raise RuntimeError('no progress in 30 min '+str(p.path))
        r=finish(p,False)
        if not r['rc']:return r
        if not transient(r) or i==3:raise RuntimeError(r)
        if gpu:cooling[g]=time.time()+120
        time.sleep(15*2**i)
def main(s):
    global sup
    sup=s
    try:
        for name in ('BLOCKED','MORNING.md'):
            if Path(name).exists() and (name=='BLOCKED' or time.time()<s.due and 'BLOCKED' in Path(name).read_text()[:100]):
                Path(name).replace('review/'+str(time.time_ns())+'-'+name)
        assert read('plans/labels.json')['status']=='PASS'
        scan()
        s.phase('PREFLIGHT','逐波复核历史记录与原始签名')
        hist=spawn('history',['src/history15.py'])
        release('night')
        import night
        night.main(sys.modules[__name__],hist)
    finally:
        for p in list(procs.values()):
            try:terminate(p)
            except Exception:traceback.print_exc()
