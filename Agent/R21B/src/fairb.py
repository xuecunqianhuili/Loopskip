"""Formal fixed-slot coordinator. Only own named worker groups and dispatch leases."""
import sys,os,time,traceback,contextlib,json,fcntl,math
from pathlib import Path
import control as M
import pipeline as c
import fleet,evalb
from evalproto import read,atomic,digest,canonical
from fairlease import sample,measure,Lease,choose,live,children,MODEL,GL
from collections import Counter,deque
D=Path.cwd()
cases=['Adaptive','Shuffle']
units={(k,w) for k in cases for w in range(500)}
protection=Path('run/incumbent.json')
workers={};cool={};retired=[];inc=None;view={};launches={};done=set();proof={};tasks=[]
def path(j):return D/'recordings'/j[0]/f'wave_{j[1]:03d}.json'
def commit(j,log=True):
    if j in done or not path(j).exists():return
    x=evalb.checked('formal',*j,proof[j[0]])
    done.add(j)
    if log:M.log('logs/commits.jsonl',dict(at=M.bj(),ts=time.time(),stage='formal',case=j[0],w=j[1],seconds=x['wave_s'],path=str(path(j).relative_to(D)),sha256=digest(path(j)),gpu=x['execution']['physical']['gpu']))
def reserve_old():
    global inc
    if not protection.is_file():return
    item=read(protection)
    if item.get('kind')=='shuffle_shard' or not live(item['owner']):return
    Path('run/no_admit').touch()
    if not live(item['pid']):
        Path('run/drain').touch();return
    inc=Lease(item['gpu'],item['render'],item['pid'])
    while not inc.claim(measure()):time.sleep(.1)
def incumbent():
    global inc
    if not protection.is_file():return set()
    x=read(protection)
    if x.get('kind')=='shuffle_shard':
        if live(x['owner']):return {tuple(z) for z in x['keep']}-done
        return set()
    if not live(x['owner']):
        if inc:retired.append(inc);inc=None
        return set()
    rest={tuple(z) for z in x['keep']}-done
    if not live(x['pid']) or len(rest)<=3:Path('run/drain').touch()
    return rest
def active():
    a={str(p.pid):dict(gpu=p.card,stage=p.job,log=str(p.path),job=p.unit)for p in c.procs.values()}
    if inc and live(inc.pid):a[str(inc.pid)]=dict(gpu=inc.card,stage='formal',job='resident',log=read(protection)['log'])
    return a
def pulse():
    now=time.time();sp=3600*len(done)/max(now-1798462306.96,1);n=len(done)
    M.update(stage='formal',batch='official',time=M.bj(),ts=now,active=active(),capacity=view,
        phase_done=n,keys_pending=1000-n,phase_total=1000,progress_by_case=dict(Counter(k for k,w in done)),
        rate_per_hour=sp,eta=M.bj(now+(1000-n)*3600/max(sp,1)),remaining_hours=(M.deadline-now)/3600,dispatch='shared_uuid_incremental')
    M.replace('FAIR_STATUS.json',M.S);M.replace('STATUS.json',M.S);M.log('logs/heartbeat.jsonl',M.S)
def tick():
    global view
    raw=sample()
    for t in list(retired):
        if t.release():retired.remove(t)
    tickets=[p.ticket for p in workers.values()]+([inc] if inc else [])
    for t in tickets:
        if t.pid and live(t.pid):t.refresh(raw)
    view=measure(raw);M.log('logs/fair_resources.jsonl',dict(ts=time.time(),dev=view,pids=list(active())))
    return raw
def start(ticket,case):
    from entrylaunch import create
    try:p=create(M,ticket,case)
    except BaseException:
        retired.append(ticket);raise
    p.ticket=ticket;p.n=0;workers[p.pid]=p;ticket.pid=p.pid;launches[p.card]=p.t0
    ticket.refresh(sample())
    M.log('logs/fair_dispatch.jsonl',dict(at=M.bj(),pid=p.pid,card=p.card,render=p.gl,need=dict(ticket.need),before=view))
def process():
    changed=False
    for pid,p in list(workers.items()):
        while p.pipe.poll():
            try:msg=p.pipe.recv()
            except (EOFError,OSError):break
            p.last=time.time()
            if msg==-2:p.ready=True
            else:
                assert msg==p.busy
                commit(msg);assert msg in done
                p.n+=1;p.lastjob=msg;p.busy=None
                print(M.bj(),'formal verified',msg,len(done),flush=True)
            p.unit='ready';changed=True
        if p.poll() is not None:
            r=c.finish(p,False);p.pipe.close();workers.pop(pid);retired.append(p.ticket);changed=True
            if p.busy:commit(p.busy)
            if r['rc']:cool[p.card]=time.time()+90
    return changed
def assign(remaining,allow):
    for p in workers.values():
        if p.busy or not p.ready or p.exit:continue
        if not remaining or not allow or getattr(p,'retire',False):
            p.exit=True
            with contextlib.suppress(OSError):p.pipe.send(-1)
            continue
        j=min(remaining,key=lambda q:(q[0]!='Adaptive',0 if p.lastjob and p.lastjob[0]==q[0] and p.lastjob[1]//62==q[1]//62 else 1,q[1]))
        remaining.remove(j)
        if path(j).exists():commit(j,False);continue
        p.pipe.send(j);p.busy=p.unit=j;p.last=time.time()
def dispatch(remaining):
    global view
    avoid={g for g,t in launches.items() if time.time()-t<15}
    if inc:avoid.add(inc.card) if time.time()-inc.began<30 else None
    n=max(0,len(remaining)-sum(not p.ready and not p.exit for p in workers.values()))
    for _ in range(n):
        ticket=choose(view,avoid,cool)
        if not ticket:break
        start(ticket,'Adaptive' if any(k=='Adaptive'for k,w in remaining) else 'Shuffle')
        avoid.add(ticket.card)
        view=measure()
def loop():
    global view
    last=scan=0
    while len(done)<1000 or workers or inc:
        changed=process();now=time.time()
        if protection.exists():
            for job in read(protection)['keep']:
                j=tuple(job)
                if j not in done and path(j).exists():commit(j,False);changed=True
        hold=incumbent()
        busy={p.busy for p in workers.values() if p.busy}
        remaining=units-done-hold-busy
        allow=now<M.deadline-100
        assign(remaining,allow)
        if now>=scan or changed:
            try:
                start_scan=time.time();raw=tick()
                if allow and remaining:dispatch(remaining)
                scan=start_scan+15
            except Exception:
                M.log('logs/fair_issues.jsonl',dict(at=M.bj(),error=traceback.format_exc()));scan=time.time()+3
        if now-last>=6 or changed:pulse();last=now
        if not allow and not workers:break
        time.sleep(.18)
    for t in retired:t.release()
    if len(done)==1000:
        import proceed
        proceed.output(M)
    else:M.update(stage='DEADLINE');M.pulse()
def main():
    for k in cases:proof[k]=evalb.signature(k,'formal')
    assert read('plans/run.json')['spec']['inference']==proof and read('checks/repeat.json')['status']=='PASS'
    reserve_old()
    for j in units:commit(j,False)
    M.update(resumed=len(done));loop()
if __name__=='__main__':main()
