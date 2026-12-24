"""Admit by available memory and UUID, lease to a single private process until its wave ends."""
from fleet import *
from status14 import bj,write
RT=D/'runtime'
def done(c):
    if c in ARCHIVE and not (CHECK/f'invalidate_{c}.json').exists():
        return (CHECK/f'replay_{c}.json').exists() and read(CHECK/f'replay_{c}.json')['status']=='PASS'
    p=RES/c/'run.json'
    if not p.exists():return False
    v=read(p)
    assert v['episodes']==2000 and v['waves']==500 and v['signature_sha256']==read(PL/'frozen.json')['signatures'][c]
    return True
def count(c,stage='formal'):
    return len(list(target(c,stage,0).parent.glob('wave_???.json')))
def player(c):
    with (RT/f'{c}.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
def state(c):
    k=RT/f'status_{c}.json'
    return read(k) if k.exists() else {}
def event(action,**kw):
    line=dict(beijing=bj(),utc=now(),action=action,**kw)
    log(LOGS/'controller.jsonl',line)
    print(line,flush=True)
def fatal(c,rc):
    log(LOGS/'exceptions.jsonl',dict(utc=now(),case=c,rc=rc))
    event('failed',case=c,rc=rc)
def main():
    lock=open(RT/'master.lock','a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return print('Already running')
    assert (CHECK/'step0.json').exists()
    assert read(CHECK/'step0.json')['status']=='PASS' and read(PL/'frozen.json')['status']=='FROZEN'
    write(RT/'master.json',dict(pid=os.getpid(),started=bj(),source=digest(__file__)))
    jobs={}
    last_owners={}
    paused={}
    bench_gpu=None
    bench=None
    cpu={}
    prev=None
    nxt=0
    while True:
        t=time.time()
        dev=scan()
        if not done('F150'):check_replay()
        ready=service(dev,set(),request=True)
        for pool in (jobs,cpu):
            for c,proc in list(pool.items()):
                rc=proc.poll()
                if rc is None:continue
                del pool[c]
                event('exit',case=c,pid=proc.pid,rc=rc)
                if rc:
                    fatal(c,rc)
                    paused[c]=t+240
        if not done('F150') and not background and (RT/'initial_transfer_done').exists():
            needed=[w for w in REPEATS if not any(replay.receipt(g,w).exists() for g in IDS)]
            if needed and ready:
                g=ready.pop(0)
                background[g]=launch(['src/replay.py',g,0,62,*[w for w in needed if w not in (0,62)]],LOGS/f'legacy_{g}_{time.time_ns()}.log',g)
        for c in ARCHIVE:
            if paused.get(c,0)>t or c in cpu or c in jobs or player(c):continue
            if c=='F150' and not done(c):continue
            if c!='F150' and count(c,'replay')<8:continue
            if not (CHECK/f'rev_raw_{c}.json').exists():
                cpu[c]=launch(['src/rev_replay.py',c],LOGS/f'{c}_compare.log')
        pending=[c for c in GROUPS+ARCHIVE if (c in GROUPS or (CHECK/f'invalidate_{c}.json').exists()) and not done(c)]
        accepted=[c for c in ARCHIVE+GROUPS if done(c)]
        if prev!=accepted:
            event('complete_groups',accepted=accepted)
            prev=accepted
            nxt=0
        if 'stats' not in cpu and t>paused.get('stats',0) and all((CHECK/f'rev_raw_{c}.json').exists() for c in ARCHIVE) and (D/'src/rev_stats.ready').exists():
            q=CHECK/'rev_stats.json'
            if not q.exists() or set(read(q)['cases'])!=set(accepted):
                cpu['stats']=launch(['src/rev_stats.py'],LOGS/'stats.log')
        if bench and bench.poll() is not None:
            event('benchmark_exit',gpu=bench_gpu,rc=bench.returncode)
            if bench.returncode:
                fatal('bench',bench.returncode)
                paused['bench']=t+240
            bench_gpu=bench=None
        eligible=[g for g in dev if (CHECK/f'gpu{g}.json').exists() and g not in background and
            not (RT/f'quarantine{g}.json').exists() and dev[g]['temp']<83 and
            (g in ready or not available(g)) and t>=cool.get(g,0)]
        if not (CHECK/'bench.json').exists() and (D/'src/bench.ready').exists() and t>paused.get('bench',0) and all(target('F60','formal',w['wave']).exists() for w in P['waves'] if any(s['episode'] in (0,17,34) for s in w['slots'])):
            if bench_gpu is None:
                options=[g for g in eligible if (CHECK/f'path_gpu{g}.json').exists() and dev[g]['free']>free_min and dev[g]['temp']<76]
                if options:
                    bench_gpu=min(options,key=lambda g:(dev[g]['util'],-dev[g]['free']))
                    event('reserve_bench',gpu=bench_gpu)
            if bench is None and bench_gpu is not None:
                if bench_gpu not in eligible:bench_gpu=None
                elif bench_gpu in ready and last_owners.get(str(bench_gpu))=='bench':
                    bench=launch(['src/bench.py',bench_gpu],LOGS/'bench.log',bench_gpu)
                    event('benchmark_start',gpu=bench_gpu,pid=bench.pid)
        owners={}
        if bench_gpu is not None:owners[str(bench_gpu)]='bench'
        pool=[g for g in eligible if g!=bench_gpu]
        active=[c for c in pending if t>=paused.get(c,0)]
        history=[c for c in ARCHIVE[1:] if not done(c) and count(c,'replay')<8 and t>=paused.get(c,0)]
        if active:
            leader=active[0]
            claims=[(leader,len(pool))]
            if len(pool)>=2 and history:
                n=min(len(pool)-1,len(history)*(2 if len(pool)>5 else 1))
                claims=[(leader,len(pool)-n)]+[(c,n//len(history)+(i<n%len(history))) for i,c in enumerate(history)]
            elif len(active)>1 and count(leader)>425:
                left=500-count(leader)
                busy={int(g) for g,v in state(leader).get('running',{}).items() if v!='draining'}
                n=max(0,min(len(pool),max(len(busy),min((left+9)//10,len(pool)))))
                claims=[(leader,n),(active[1],len(pool)-n)]
        else:claims=[(history[0],len(pool))] if history else []
        for c,n in claims:
            current=state(c).get('running',{})
            choices=sorted(pool,key=lambda g:(str(g) not in current,last_owners.get(str(g))!=c,dev[g]['util'],-dev[g]['free']))
            for g in choices[:n]:
                owners[str(g)]=c
                pool.remove(g)
        if owners!=last_owners or not (RT/'owners.json').exists():
            write(RT/'owners.json',owners)
            event('assign',owners=owners)
            last_owners=owners
        for c in set(owners.values())-{'bench'}:
            if c not in jobs and not player(c):
                jobs[c]=launch(['src/case14.py',c],LOGS/f'{c}.log')
                event('worker_pool',case=c,pid=jobs[c].pid)
        if t>=nxt:
            if (D/'src/progress.py').exists():
                rc=subprocess.call([sys.executable,'src/progress.py'])
                if rc:fatal('progress',rc)
            nxt=t+90
        if len(accepted)==13 and (CHECK/'bench.json').exists() and not cpu and not jobs and not bench:
            event('raw_ready')
            return
        time.sleep(6 if eligible or jobs or background else 65)
if __name__=='__main__':main()
