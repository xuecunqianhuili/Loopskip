"""R21 durable supervisor. R17 process launcher, leases by available resources and result-driven resume."""
import sys,os,json,signal,time,traceback,threading,fcntl,datetime,contextlib
from collections import Counter
from multiprocessing import Pipe
from pathlib import Path
from evalproto import D,atomic,read,digest,canonical,now,REPEATS
import pipeline as c
import collect21 as coll
S=dict(stage='START',pid=os.getpid(),started=now(),active={},wait_s=0,error=None,anchors=7680,
       roots=2560,branches=0,branch_total=15360,suffix_steps=0,waves=0,episodes=0,
       smoke_nulls=0,smoke_b=0,suffix_checks=0,timing='B1_PENDING',retries=0,eta=None)
halt=threading.Event();mutex=threading.RLock()
c.sup=sys.modules[__name__]
def update(**kwargs):
    with mutex:S.update(kwargs)
def log(path,entry):
    with mutex,open(path,'a') as f:print(json.dumps(entry,ensure_ascii=False),file=f)
def replace(path,data):
    file=Path(path);tmp=file.with_suffix('.'+str(time.time_ns())+'.tmp')
    with tmp.open('x') as f:
        f.write(data if isinstance(data,str) else json.dumps(data,indent=2,ensure_ascii=False)+'\n')
        f.flush();os.fsync(f.fileno())
    tmp.replace(file)
def beat():
    with mutex:
        live={p.pid:dict(gpu=p.card,stage=S['stage'] if p.job=='smoke' else p.job,unit=p.unit,log=str(p.path)) for p in list(c.procs.values()) if p.card is not None}
        update(heartbeat=now(),active=live,gpus=sorted(set(p['gpu'] for p in live.values())),episodes=S['waves']*4)
        replace('STATUS.json',S);log('logs/heartbeat.jsonl',S)
        print(S['heartbeat'],S['stage'],S['branches'],S['waves'],len(live),S.get('eta'),flush=True)
def pulse():
    last=time.time()
    while not halt.wait(20):
        try:
            beat()
            if time.time()-last>=1200:
                log('logs/inspection.jsonl',dict(S,free_bytes=os.statvfs('.').f_bavail*os.statvfs('.').f_frsize))
                last=time.time()
        except Exception:traceback.print_exc()
def phase(name):
    update(stage=name,eta=None,phase_start=now(),rate_per_hour=None);beat()
def cpu():
    v=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(v),v[3]+v[4]
from admission21 import runnable
def launch(stage,g):
    a,b=Pipe();fd=b.fileno()
    args=['src/collect21.py'] if stage in ('smoke','production') else ['src/eval21.py',stage,str(time.time_ns())]
    p=c.spawn(stage,[*args,os.getpid(),fd],g,(fd,))
    b.close();p.pipe=a;p.busy=None;p.ready=False;p.retiring=False;p.recent=None
    return p

class Fleet:
    def __init__(self):
        self.workers={};self.scan=0;self.dev={};self.cpu=cpu();self.timing=None
        self.collection=set();self.epoch=time.time()
    def record(self,stage,unit,repair=False):
        key=(stage,*unit)
        if key in self.collection:return True
        d=coll.validated(stage,unit,self.sig,repair)
        if not d:return False
        self.collection.add(key)
        n=len(d['rows']);w,j,k=unit
        field=('smoke_nulls' if k=='null' else 'smoke_b') if stage=='smoke' else 'suffix_checks' if k=='null' else 'branches'
        S[field]+=n
        steps=sum(r['steps']-r['start'] for r in d['rows'])
        if field=='branches':S['suffix_steps']+=steps
        if not repair:
            update(progress_at=now())
            log('logs/commits.jsonl',dict(stage=stage,unit=unit,sha256=d['sha256'],pid=d['pid'],gpu=d['gpu'],n=n,
                steps=steps,elapsed=d['elapsed_s'],time=now()))
        return True
    def complete(self,stage,job):
        if stage in ('smoke','production'):
            return all([self.record(stage,u,True) for u in coll.tasks(job,stage)])
        import eval21
        path=eval21.target(stage,*job)
        if not path.exists():return False
        eval21.checked(stage,*job)
        return True
    def stop(self):
        for p in self.workers.values():
            if p.poll() is None:
                with contextlib.suppress(OSError):p.pipe.send(-1)
        for p in self.workers.values():
            try:p.wait(timeout=150);c.finish(p,False)
            except c.sp.TimeoutExpired:c.terminate(p)
            p.pipe.close()
        self.workers.clear()
    def group(self,stage,jobs,keep=False):
        phase(stage);iscol=stage in ('smoke','production')
        todo={job for job in jobs if not self.complete(stage,job)}
        done=len(jobs)-len(todo)
        if stage=='formal':update(waves=done)
        failed=Counter();start=time.time();last=0
        field='branches' if stage=='production' else 'waves' if stage=='formal' else None
        initial=S[field] if field else done
        total=15360 if stage=='production' else len(jobs)
        while todo or any(p.busy is not None for p in self.workers.values()):
            for pid,p in list(self.workers.items()):
                while p.pipe.poll():
                    try:msg=p.pipe.recv()
                    except (EOFError,ConnectionResetError):break
                    p.last=time.time()
                    if msg==-2:
                        p.unit='ready';p.ready=True
                    elif isinstance(msg,tuple) and msg[0]=='part':
                        assert self.record(stage,msg[1])
                    else:
                        assert msg==p.busy and self.complete(stage,msg)
                        p.recent=msg;p.busy=None;p.unit='ready';done+=1
                        if stage=='formal':update(waves=done)
                        update(progress_at=now())
                        print(now(),stage,msg,'verified',done,flush=True)
                rc=p.poll()
                if rc is None and time.time()-max(p.last,p.path.stat().st_mtime)>1200:
                    print('local watchdog',pid,flush=True);p.terminate()
                if rc is not None:
                    self.workers.pop(pid);p.pipe.close();r=c.finish(p,False)
                    if p.busy is not None:
                        if self.complete(stage,p.busy):done+=1
                        else:todo.add(p.busy)
                    if rc==0 and p.retiring:continue
                    failed[p.card]+=1;S['retries']+=1
                    c.cooling[p.card]=time.time()+min(300,30*failed[p.card])
                    if not c.transient(r):
                        if 'cross-device drift' in r.get('tail',''):c.quarantine.add(p.card)
                        elif sum(failed.values())>=2:raise RuntimeError(r)
                    if len(c.quarantine)==8:raise RuntimeError('GPU evidence mismatch')
            t=time.time()
            if t-self.scan>=12 or not self.dev:
                self.dev=c.scan();self.scan=t
                a,b=cpu();x,y=self.cpu;self.cpu=(a,b)
                idle=(b-y)*len(os.sched_getaffinity(0))/max(a-x,1)
                update(cpu_idle_cores=round(idle,2))
                if not iscol:self.poll_timing()
                counts=Counter(p.card for p in c.procs.values())
                need=len(todo)-sum(p.busy is None and not p.retiring for p in self.workers.values())
                for g in runnable(self.dev,counts,idle)[:max(0,need)]:
                    if self.timing and self.timing.card==g:continue
                    if any(p.card==g and (not p.ready or not p.recent and p.recent!=0) for p in self.workers.values()):continue
                    p=launch(stage,g);self.workers[p.pid]=p
            for p in self.workers.values():
                if not p.ready or p.retiring or p.busy is not None:continue
                if not todo and keep:continue
                if not todo or (self.dev.get(p.card,{}).get('free',99999)<2800 and not any(q.retiring and q.card==p.card for q in self.workers.values())):
                    p.retiring=True
                    with contextlib.suppress(OSError):p.pipe.send(-1)
                    continue
                if iscol:
                    # Same-task affinity for native fixture reuse. Long and short suites progress together.
                    chunk=len(range(640))//4
                    def priority(w):
                        return (0 if p.recent is not None and self.taskids[w]==self.taskids[p.recent] else 1,
                                w%chunk,w//chunk)
                else:
                    def priority(job):
                        return (0 if p.recent and job[1]//62==p.recent[1]//62 else 1,job[1]%62,job[1]//62,job[0])
                unit=min(todo,key=priority)
                p.busy=p.unit=unit;p.last=t;todo.remove(unit)
                try:p.pipe.send((stage,unit) if iscol else unit)
                except OSError:continue
            if t-last>=15:
                last=t
                n=S[field] if field else done
                rate=(n-initial)/max(1,t-start)
                eta=datetime.datetime.fromtimestamp(t+(total-n)/rate,datetime.timezone.utc).isoformat() if rate>0 else None
                update(eta=eta,rate_per_hour=round(rate*3600,2),stage_units=n,stage_total=total,stage_elapsed_s=t-start,
                       eta_basis='current stage, measured committed throughput',queue=len(todo),quarantine=list(c.quarantine))
                beat()
            if todo or any(p.busy is not None for p in self.workers.values()):time.sleep(.35 if self.workers else 5)
        if not keep:self.stop()
        if stage=='formal':update(waves=done)
        beat()
    def collect(self):
        cfg=coll.signature()
        atomic(D/'plans/collection.json',cfg);self.sig=cfg['signature']
        roots=coll.c.lines(coll.OLD/'plans/roots.jsonl')
        self.taskids=[(r['suite'],r['task_id']) for r in roots[::4]]
        self.group('smoke',coll.quality()[0],True)
        coll.check_smoke(self.sig);update(empty_intervention='PASS')
        self.group('production',range(640))
        assert S['branches']==15360 and S['suffix_checks']==len(coll.quality()[1])

def stop_signal(*a):raise InterruptedError('R21 stop')
if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop_signal)
    os.set_inheritable(9,False)
    worker=threading.Thread(target=pulse,daemon=True);worker.start()
    fleet=Fleet()
    try:
        assert read('checks/old.json')['anchors']==7680
        assert read('plans/protocol.json')['signature']==canonical(read('plans/protocol.json')['spec'])
        fleet.collect()
        from downstream21 import advance
        advance(fleet,c,phase,beat,update,replace,S)
    except BaseException as e:
        traceback.print_exc()
        update(error=repr(e),failed_stage=S['stage'],stage='INTERRUPTED');raise
    finally:
        halt.set()
        for p in list(c.procs.values()):c.terminate(p)
        beat()
