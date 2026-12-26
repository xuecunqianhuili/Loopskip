"""R14C leases. Only case14 can commit new waves. Its case and GPU locks survive controller restart."""
from fleet import *
import datetime,math
RT=D/'runtime'
A,B=GROUPS
def get(p,d=None):
    return read(p) if p.exists() else d
def busy(k):
    with (RT/f'{k}.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
def count(c,s='formal'):
    return len(list(target(c,s,0).parent.glob('wave_???.json')))
def event(kind,**kw):
    v=dict(bjt=bj(),event=kind,**kw)
    log(LOGS/'controller.jsonl',v)
    print(v,flush=True)
def verify():
    f=PL/'frozen.json'
    assert digest(f)==f.with_suffix('.sha256').read_text().split()[0]
    z=read(f)
    assert z['formal']==GROUPS and set(z['signatures'])==set(GROUPS)
    for k,h in z['versions'].items():assert digest(D/k)==h,k
    for c in GROUPS:assert make(c)['signature_sha256']==z['signatures'][c]
def main():
    lock=open(RT/'master.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify()
    write(RT/'master.json',dict(pid=os.getpid(),started=bj(),source=digest(__file__)))
    procs={}
    prev={}
    reserve=None
    until={}
    nxt=0
    prev_complete=[]
    while True:
        t=time.time()
        try:dev=scan()
        except (subprocess.SubprocessError,OSError) as e:
            event('scan_error',error=str(e));time.sleep(10);continue
        for k,p in list(procs.items()):
            rc=p.poll()
            if rc is None:continue
            del procs[k]
            if k!='status' or rc:event('exit',job=k,pid=p.pid,rc=rc)
            if k=='bench':reserve=None
            if rc:
                until[k]=t+(60 if rc==75 else 300)
                log(LOGS/'exceptions.jsonl',dict(case=k,rc=rc,at=bj(),pid=p.pid))
        complete=[c for c in GROUPS if (RES/c/'run.json').exists()]
        if complete!=prev_complete:
            event('published',cases=complete)
            prev_complete=complete
            nxt=0
        ready=lambda c:t>=until.get(c,0) and not (RT/f'pause_{c}').exists()
        pending=[c for c in GROUPS if c not in complete and ready(c)]
        # Never target a different UUID. Deny explicit reservations and give back memory between waves.
        deny=set(get(RT/'reserved.json',[]))
        old=get(RT/'owners.json',{})
        legal=[g for g in dev if dev[g]['uuid'] not in deny and dev[g]['temp']<83 and
               not (RT/f'quarantine{g}.json').exists() and (CHECK/f'gpu{g}.json').exists()]
        free={g for g in legal if available(g)}
        ranked=sorted(legal,key=lambda g:(g not in free,dev[g]['util'],-dev[g]['free']))
        usable=[g for g in ranked if dev[g]['free']>=(free_min if g in free else 3400)]
        gate={c:(CHECK/f'repeat_{c}.json').exists() for c in GROUPS}
        waves={c:count(c) for c in GROUPS}
        # Run same-card B1 during spare capacity or after the second gate. Keep full module replay for tail.
        b1=(CHECK/'bench/b1.json').exists()
        timed=(CHECK/'bench/all.json').exists()
        bench_ok=(D/'src/bench.ready').exists() and ready('bench') and not timed
        if prev.get('inherited_bench') and not busy('bench'):
            reserve=None
            prev['inherited_bench']=False
        if timed or (b1 and not busy('bench') and 'bench' not in procs and not prev.get('saw_b1')):
            reserve=None
        prev['saw_b1']=b1
        if busy('bench') and reserve is None:
            prev['inherited_bench']=True
            reserve=next((int(k) for k,x in old.items() if x=='bench'),None)
        canbench=[g for g in ranked if dev[g]['temp']<76 and any(CHECK.glob(f'path_gpu{g}_*.json')) and
                  (g not in free or dev[g]['free']>=8500)]
        if 'bench' not in procs and not busy('bench'):
            if reserve not in canbench or not bench_ok:reserve=None
            if bench_ok and reserve is None:
                spare=[g for g in canbench if g in free and g not in usable]
                soon=waves[A]>=475 or A in complete
                b1_due=not b1 and (all(gate.values()) or time.time()>1798116600)
                mods_due=b1 and (soon or len(usable)>=6)
                if spare:reserve=spare[0]
                elif not pending or (waves[A]+waves[B]>=990) or (len(usable)>1 and (b1_due or mods_due)):
                    options=[g for g in canbench if g in usable]
                    if options:
                        reserve=min(options,key=lambda g:(old.get(str(g))==A,g not in free,dev[g]['util'],-dev[g]['free']))
            if reserve is not None and reserve in free and old.get(str(reserve))=='bench':
                scope='all' if b1 or waves[A]>=475 or not pending else 'b1'
                procs['bench']=launch(['src/bench.py',reserve,scope],LOGS/'bench/run.log',reserve)
                event('benchmark',gpu=reserve,scope=scope,pid=procs['bench'].pid)
        owners={} if reserve is None else {str(reserve):'bench'}
        pool=[g for g in usable if g!=reserve]
        if pending:
            first=pending[0]
            for g in pool:owners[str(g)]=first
            if len(pending)==2:
                if len(pool)>1 and not gate[B]:
                    take=max(1,len(pool)//3)
                    for g in sorted(pool,key=lambda g:old.get(str(g))!=B)[:take]:owners[str(g)]=B
                elif gate[B] and len(pool)>1 and (not gate[A] or waves[B]<1):
                    # Start scoring as soon as that path is verified. Drain at wave boundaries.
                    owners[str(min(pool,key=lambda g:old.get(str(g))!=B))]=B
                elif gate[A] and gate[B] and waves[A]<440 and len(pool)>=4:
                    # Constrain secondary concurrency from recent validated wave throughput.
                    status_=get(D/'STATUS.json',{}).get('groups',{}).get(A,{})
                    cost=status_.get('worker_s_per_wave',66.374)
                    deadline=datetime.datetime.fromisoformat('2026-12-24T22:00:00+08:00').timestamp()
                    useful=(deadline-time.time()-600)
                    need=math.ceil((500-waves[A])*cost*1.15/max(1,useful))
                    idle=max(0,len(pool)-max(2,need)) if status_.get('worker_s_source')=='window' and status_['span']>=600 else 0
                    # Avoid cold reloads and long simulator reset prefixes caused by repeated card switches.
                    previous=sum(old.get(str(g))==B for g in pool)
                    idle=min(idle,len(pool)//3)
                    if 0<previous<=len(pool)//3 and len(pool)-previous>=2 and (500-waves[A])*cost/(len(pool)-previous)<useful:
                        idle=previous
                    for g in sorted(pool,key=lambda g:(old.get(str(g))!=B,g not in free))[:idle]:
                        owners[str(g)]=B
                if gate[A] and waves[A]>=440:
                    running=get(RT/f'status_{A}.json',{}).get('running',{})
                    for g in pool:
                        if old.get(str(g))==B and len(running)>0:owners[str(g)]=B
                        if str(g) not in running or running[str(g)]=='draining':
                            if waves[A]>=494 or waves[A]+10*len(running)>500:owners[str(g)]=B
                    if A not in owners.values() and waves[A]<500 and pool:owners[str(pool[0])]=A
        if owners!=old:
            write(RT/'owners.json',owners)
            event('assign',owners=owners,prior=old,waves=waves)
        for c in pending:
            if c not in procs and not busy(c) and (c in owners.values() or waves[c]==500):
                procs[c]=launch(['src/case14.py',c],LOGS/f'{c}.log')
                event('case_start',case=c,pid=procs[c].pid)
        if t>=nxt:
            if (D/'src/report_c.py').exists() and (D/'src/report.ready').exists():
                if 'status' not in procs and ready('status'):
                    procs['status']=launch(['src/report_c.py'],LOGS/'progress.log')
            nxt=t+25
        if len(complete)==1 and (D/'src/stats.ready').exists() and 'stats' not in procs and ready('stats'):
            if not set(complete)<=set(get(CHECK/'audit_c.json',{}).get('groups',{})) or not set(complete)<=set(get(CHECK/'stats.json',{}).get('cases',[])):
                procs['stats']=launch(['src/review.py',*complete],LOGS/'review.log')
        if len(complete)==2 and timed and not busy('bench') and not procs.keys()-{'status'}:
            if (D/'src/delivery.ready').exists():
                event('raw_ready')
                return
        time.sleep(6)
if __name__=='__main__':main()
