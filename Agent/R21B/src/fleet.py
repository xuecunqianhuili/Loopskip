"""Persistent fixed-slot work queue using local pipes. Read-only across the project boundary."""
import time,os,re,sys,datetime,json,math,traceback,contextlib,subprocess,statistics
from pathlib import Path
from collections import Counter,deque
from multiprocessing import Pipe
import pipeline as c
import evalb
from coexist import continuing
from evalproto import D,atomic,read,digest,canonical,now
def last_interval():
    # Replay peer free memory after reserving their measured commitments.
    # Do not take credit for any memory occupied by an earlier worker.
    rows=deque(maxlen=115)
    with open('logs/resources.jsonl','rb') as f:
        begin=max(0,f.seek(0,2)-650000)
        f.seek(begin)
        if begin:f.readline()
        for line in f:
            if not line.startswith(b'{') or not line.endswith(b'\n'):continue
            z=json.loads(line)
            if time.time()-z['ts']<=540:rows.append(z)
    return rows
def admit(M,dev,hist,workers,idle,solo=False):
    # R22 retains up to 11600 MiB per R21B policy even through EGL transitions.
    # An exited preflight on GPU2 remains in its rolling peak for nine minutes.
    t=time.time();out=[];rows=last_interval()
    for i,d in dev.items():
        margin=d['safe']
        oncard=[p for p in workers.values() if p.card==i]
        # One release/reload between jobs is not durable spare capacity.
        past=[r['dev'][str(i)] for r in rows if str(i) in r['dev']]
        if len(past)>=12 and not d.get('r22') and d.get('r22_extra') is not None and not oncard:
            # For a first worker, include 3 minutes of actual co-tenant peaks,
            # wait for the rolling guard after any large transient release.
            stable=past[-12:]
            spare=[y['free']-y.get('r22_extra',0) for y in stable]
            if max(spare)-min(spare)<3500 and not any(y.get('r22') or y.get('reserved') for y in stable):
                margin=max(margin,min(spare)-4000)
        if oncard:
            # For expansion require 9 minutes of safe headroom with existing loads,
            # accounting for each existing policy's outstanding EGL growth.
            if not rows or t-rows[0]['ts']<500 or any(t-p.t0<540 for p in oncard):margin=0
            elif len(past)<20:margin=0
            else:margin=min(margin,min(y['safe'] for y in past))
        if len(past)>=6 and past[-6]['free']-d['free']>3800:margin=0
        hist[i].append((d['free'],margin,d['safe']))
        if d.get('reserved') or d['temp']>=79 or i in c.quarantine or c.cooling.get(i,0)>t:continue
        if any(p.card==i and (p.unit=='loading' or t-p.t0<180 or p.job=='timing') for p in list(c.procs.values())):continue
        if len(hist[i])<5:continue
        if min(s[0] for s in hist[i])<(11900 if solo else 14700) or min(s[1] for s in hist[i])<(6600 if solo else 11750):continue
        if any(p.card==i for p in workers.values()) and idle<3:continue
        out.append(i)
    return sorted(out,key=lambda g:(sum(p.card==g for p in workers.values()),-dev[g]['free']))
def spread(dev,hist,workers):
    # Separate graphics contexts from policy only if a full colocated
    # reservation would not fit. Always leave priority allocations untouched.
    current={p.card for p in workers.values()}
    blocked={g for p in workers.values() for g in getattr(p,'gl',[])}
    def ok(g):
        d=dev[g]
        return (g not in current|blocked|c.quarantine and not d.get('reserved') and d['temp']<76
                and c.cooling.get(g,0)<time.time() and len(hist[g])>=5 and 'r22_extra' in d)
    for g,d in dev.items():
        if not ok(g) or d.get('r22'):continue
        room=min(x[1] for x in hist[g])
        if room<6300 or min(x[0] for x in hist[g])<11900:continue
        # Measured resident F5 peak 5798 MiB, reserve 6300 policy + 1350 per EGL
        # after all peer reserves and 3200 extra MiB without any R22 policy here.
        local=max(0,min(4,(room+500-6300)//1350))
        gl=[g]*local
        opts=[]
        for j,v in dev.items():
            if j==g or not ok(j):continue
            safe=min(x[2] for x in hist[j])
            if safe<2700 or safe>=11600 or min(x[0] for x in hist[j])<v['r22_extra']+6200:continue
            for child in range(min(3,int((safe-1350)//1350))):opts.append((child,-safe,j))
        gl.extend(j for _,_,j in sorted(opts)[:4-local])
        if len(gl)==4:return g,gl
    return None,None
def cpu():
    a=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(a),a[3]+a[4]
def launch(M,stage,g,case,gl=None):
    a,b=Pipe()
    gl=gl or [g]*4
    os.environ['R21B_EGL_GPUS']=','.join(map(str,gl))
    try:p=c.spawn(stage,['src/evalb.py',stage,time.time_ns(),os.getpid(),b.fileno(),case],g,(b.fileno(),))
    finally:os.environ.pop('R21B_EGL_GPUS',None)
    M.log('logs/placement.jsonl',dict(at=M.bj(),stage=stage,pid=p.pid,gpu=g,render=gl))
    p.gl=gl
    b.close();p.pipe=a;p.ready=False;p.busy=None;p.exit=False;p.lastjob=None
    return p
def popjob(queue,p,stage):
    if stage=='formal':
        def schedule(q):
            k,w=q
            primary=Path('run/primary_first').exists()
            reuse=p.lastjob and p.lastjob[1]//62==w//62
            return (primary and k!='Adaptive',0 if reuse else 1,w%62,w//62,k!='Adaptive')
        return min(queue,key=schedule)
    def priority(q):
        case,w=q
        task=w//4
        return (0 if p.lastjob and p.lastjob[1]//4==task else 1,w%4,task%10,task//10,case!='R17',case)
    return min(queue,key=priority)
def start_phase(M,stage,units):
    workers={};history={i:deque(maxlen=5) for i in range(8)};finished=set();queue=set(units)
    marks={};errors=Counter();prev=cpu();scan=last=0;began=time.time();loaded=0;allow=True;lastunit=M.bj()
    def check(job,existing=False):
        case,w=job
        path=evalb.target(stage,*job)
        if not path.exists():return False
        meta=marks.setdefault(case,evalb.signature(case,stage)) if case not in marks else marks[case]
        x=evalb.checked(stage,*job,meta)
        if job not in finished:
            finished.add(job);queue.discard(job)
            if not existing:M.log('logs/commits.jsonl',dict(at=M.bj(),ts=time.time(),stage=stage,case=case,w=w,seconds=x['wave_s'],path=str(path.relative_to(D)),sha256=digest(path),gpu=x['execution']['physical']['gpu']))
        return True
    for job in sorted(queue):check(job,True)
    loaded=len(finished)
    M.update(stage=stage,phase_start=M.bj(),phase_total=len(units),resumed=loaded,phase_done=loaded,last_checkpoint=lastunit,keys_pending=len(queue));M.pulse()
    try:
        while queue or workers:
            t=time.time()
            if t>=M.deadline-120 or Path('run/drain').exists():allow=False
            if M.S.get('batch')=='003b_risk' and stage=='dev' and t>=M.deadline-13.5*3600:
                if not workers or t>=M.deadline-12.8*3600:allow=False
            if M.S.get('batch','').startswith('confirm_') and stage in ('dev','independent'):
                if t>=M.deadline-3600*max(3.0,M.S['forecast']['reserve_h']-.2):allow=False
            for pid,p in list(workers.items()):
                while p.pipe.poll():
                    try:msg=p.pipe.recv()
                    except (EOFError,OSError):break
                    p.last=time.time()
                    if msg==-2:p.ready=True;p.unit='ready'
                    else:
                        assert msg==p.busy and check(msg)
                        p.unit='ready';p.lastjob=msg;p.busy=None;lastunit=M.bj()
                        print(M.bj(),stage,'verified',msg,len(finished),'/',len(units),flush=True)
                if p.poll() is None and (t-max(p.last,p.path.stat().st_mtime)>1500 or t>=M.deadline-30):
                    p.terminate()
                if p.poll() is not None:
                    workers.pop(pid);r=c.finish(p,False);p.pipe.close()
                    if p.busy and not check(p.busy):queue.add(p.busy)
                    if r['rc']==0 and p.exit:continue
                    c.cooling[p.card]=time.time()+180
                    history[p.card].clear()
                    if p.exit and r['rc'] in (75,-15,-9):
                        c.cooling[p.card]=time.time()+240
                        continue
                    errors[p.card]+=1
                    if not c.transient(r) and not p.exit:raise RuntimeError(r)
                    if errors[p.card]>=3:c.quarantine.add(p.card)
            if t-scan>=14:
                scan=t
                dev=M.capacity()
                a,b=cpu();x,y=prev;prev=(a,b);idle=(b-y)*len(os.sched_getaffinity(0))/max(a-x,1)
                ready=admit(M,dev,history,workers,idle)
                # Prefer complete on-card placement when the 4-renderer
                # envelope fits after all explicit reservations.
                for g,d in dev.items():
                    if g in ready or d.get('reserved') or d.get('r22') or g in c.quarantine or c.cooling.get(g,0)>t or d['temp']>=76:continue
                    if any(g==p.card or g in p.gl for p in workers.values()):continue
                    if len(history[g])>=5 and min(x[1] for x in history[g])>=11200 and min(x[0] for x in history[g])>=15200:
                        ready.append(g)
                if stage=='formal' and not Path('run/primary_first').exists() and len(finished)-loaded>=20:
                    seconds_per_wave=(t-began)/(len(finished)-loaded)
                    available=(M.deadline-t-1800)
                    if (len(units)-len(finished))*seconds_per_wave*1.12>available:
                        M.log('logs/forecast.jsonl',dict(at=M.bj(),focus='Adaptive',seconds_per_wave=seconds_per_wave,available=available,done=len(finished)))
                        Path('run/primary_first').touch()
                need=len(queue)-sum(not p.exit and not p.busy for p in workers.values())
                M.update(idle_cores=round(idle,2),eligible=ready,quarantine=list(c.quarantine))
                gl_count=Counter(g for p in workers.values() for g in p.gl if p.card!=g)
                for p in list(workers.values()):
                    d=dev.get(p.card)
                    if not d or p.exit:continue
                    graphics={h:dict(reason=continuing(dev[h],gl_count[h]),device=dev[h]) for h in set(p.gl)-{p.card}}
                    alarm=[h for h,v in graphics.items() if v['reason']]
                    if alarm or d.get('reserved') or d['free']<max(3000,d.get('r22_extra',0)+1900):
                        M.log('logs/yields.jsonl',dict(time=M.bj(),pid=p.pid,dev=d,job=p.busy,alarm=alarm,graphics=graphics))
                        p.exit=True;c.cooling[p.card]=t+300;p.terminate()
                if allow and need>0 and not Path('run/no_admit').exists():
                    placement={}
                    if not ready and (not workers or idle>2.5):
                        alt,gl=spread(dev,history,workers)
                        if gl:
                            ready=[alt];placement[alt]=gl
                    for g in ready[:min(need,max(1,int(idle/2.0)))]:
                        if workers and idle<1.3:break
                        case=sorted(queue,key=lambda q:(q[0]!='R17',q[0]))[0][0]
                        p=launch(M,stage,g,case,placement.get(g));workers[p.pid]=p
                        for j in set(p.gl+[g]):history[j].clear()
                        idle-=2.2
            for p in workers.values():
                if not p.ready or p.busy or p.exit:continue
                if not queue or not allow:
                    p.exit=True
                    with contextlib.suppress(OSError):p.pipe.send(-1)
                    continue
                job=popjob(queue,p,stage);queue.remove(job)
                assert not evalb.target(stage,*job).exists()
                p.busy=p.unit=job;p.last=t
                try:p.pipe.send(job)
                except OSError:pass
            if t-last>15 or not workers:
                last=t;n=len(finished);speed=(n-loaded)*3600/max(t-began,1)
                M.update(phase_done=n,keys_pending=len(units)-n,rate_per_hour=speed,eta=M.bj(t+(len(units)-n)*3600/speed) if speed else None,
                         last_checkpoint=lastunit,progress_by_case=dict(Counter(k for k,w in finished)),paused=not allow)
                M.pulse()
            if not workers and not allow:break
            if workers or queue:time.sleep(.5 if workers else 5)
    finally:
        for p in workers.values():c.terminate(p)
    M.update(phase_done=len(finished),keys_pending=len(units)-len(finished),progress_by_case=dict(Counter(k for k,w in finished)))
    M.pulse()
    return len(finished)==len(units)
def run(M):
    assert read('checks/data.json')['status']=='PASS'
    assert read('checks/preflight2.json')['proof']==read('../R21/checks/preflight3.json')['proof']
    while time.time()<M.deadline-110:
        if Path('run/drain').exists():M.update(stage='PAUSED');M.pulse();break
        if Path('run/next.py').exists():
            runfile=Path('run/next.py');scope={}
            exec(compile(runfile.read_text(),str(runfile),'exec'),scope);scope['advance'](M);return
        todo=[p for p in sorted(Path('plans/queue').glob('*.json')) if not Path('checks/queue',p.name).exists()]
        if not todo:
            M.update(stage='ready');M.capacity();M.pulse();time.sleep(15);continue
        req=read(todo[0]);assert canonical(req['spec'])==req['signature']
        M.update(batch=todo[0].stem);item=req['spec']
        if item['type']=='waves':
            units=[(k,w) for w in item['waves'] for k in item['cases']]
            if not start_phase(M,item['stage'],units):break
        elif item['type']=='script':
            from executor import command
            if not command(M,item):break
        atomic(Path('checks/queue',todo[0].name),dict(status='PASS',signature=req['signature'],finished=M.bj()))
    if time.time()>=M.deadline-120:M.update(stage='DEADLINE')
