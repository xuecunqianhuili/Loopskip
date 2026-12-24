"""Admission and deadline management. A scoring case owns runtime/run.lock."""
from fleet import *
from datetime import datetime
from status14 import BJT
import statistics
deadline=datetime(2026,12,24,8,tzinfo=BJT).timestamp()
def complete(c):
    path=RES/c/'run.json'
    if not path.exists():return False
    v=read(path)
    assert v['episodes']==2000 and v['waves']==500 and v['signature_sha256']==read(RES/c/'spec.json')['signature_sha256']
    return True
def locked():
    with (D/'runtime/run.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
def ready(c):
    return not c.startswith(('X','R')) or (PL/('locked_N2.sha256' if c.endswith('30') else 'locked_N5.sha256')).exists()
def forecast(c):
    done=[(k,read(RES/k/'run.json')['full_elapsed_s']) for k in GROUPS if complete(k)]
    low=[s for k,s in done if '138' not in k]
    high=[s for k,s in done if '138' in k]
    base=statistics.median(low[-3:]) if low else 3600
    guess=(statistics.median(high) if high else base*1.55) if '138' in c else base
    cold=[sum(read(f)['net_s'] for f in (LOGS/k).glob('repeat*/*/session.json')) for k,_ in done]
    return guess+(statistics.median(cold) if cold else 300)
def allowed(c):
    if (D/'recordings'/c).exists():return True
    if (CHECK/'repeat'/c).exists() and time.time()+forecast(c)-300<deadline:return True
    need=[c]
    if c in ('X30','X138','E30') and not complete(GROUPS[GROUPS.index(c)+1]):
        need.append(GROUPS[GROUPS.index(c)+1])
    seconds=sum(forecast(k) for k in need)
    value=time.time()+seconds+150<deadline
    log(LOGS/'schedule.jsonl',dict(beijing=bj(),cases=need,required_seconds=seconds,eta=bj(time.time()+seconds),allowed=value))
    return value
def run(case):
    out=LOGS/f'{case}.log'
    proc=launch(['src/case14.py',case],out)
    return proc
def cpu(script,*args):
    with (LOGS/'refresh.log').open('a') as fp:
        print(bj(),script,args,file=fp,flush=True)
        return subprocess.run([sys.executable,'src/'+script+'.py',*args],stdout=fp,stderr=subprocess.STDOUT).returncode
def main():
    lock=open(D/'runtime/overnight.lock','a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('Monitoring existing controller',read(D/'STATUS.json'))
        return
    write(D/'runtime/master.json',dict(pid=os.getpid(),start=bj(),deadline=bj(deadline),sha=digest(__file__)))
    proc=timing_proc=None
    next_probe=next_refresh=next_report=0
    last_set=None
    prev=None
    seen=set()
    while True:
        t=time.time()
        if timing_proc and timing_proc.poll() is not None:
            rc=timing_proc.returncode
            timing_proc=None
            if rc:log(LOGS/'exceptions.jsonl',dict(beijing=bj(),stage='b1',rc=rc))
        if t>=next_probe and timing_proc is None and not (CHECK/'b1.json').exists() and ready('X30') and ready('X138'):
            dev=scan()
            choices=[g for g,v in dev.items() if v['free']>=8500 and v['temp']<83 and available(g)]
            if choices and t+440<deadline:
                g=min(choices,key=lambda i:(dev[i]['free']>=free_min,dev[i]['util'],-dev[i]['free']))
                timing_proc=launch(['src/b1.py',g],LOGS/'b1.log',g)
            next_probe=t+80
        if proc and proc.poll() is not None:
            if proc.returncode and not complete(prev):
                status('error',prev,reason=f'logs/{prev}.log')
                raise RuntimeError([prev,proc.returncode])
            proc=None
        running=locked() or proc is not None
        done=tuple(k for k in GROUPS if complete(k))
        if not running and len(done)<len(GROUPS):
            pending=[k for k in GROUPS if k not in done and ready(k)]
            if not ready('X30') or not ready('X138'):pending=[k for k in pending if k in GROUPS[:5]]
            if pending:
                k=pending[0]
                if allowed(k):
                    print(bj(),'start',k,flush=True)
                    proc=run(k)
                    prev=k
                    running=True
                else:
                    seen.add('cutoff')
            elif t+500>deadline:seen.add('cutoff')
        if (last_set!=done or t>=next_refresh) and (D/'src/rev_stats.py').exists():
            rc=cpu('rev_stats')
            if rc:log(LOGS/'exceptions.jsonl',dict(beijing=bj(),stage='rev_stats',rc=rc))
            if not rc:last_set=done
            next_refresh=t+(120 if rc else 1800)
        flags=tuple((D/f).exists() for f in ('results/b1.csv','results/offline.md','plans/locked_N5.sha256','checks/rev_stats.json'))
        stopping=not running and (len(done)==len(GROUPS) or 'cutoff' in seen)
        if not running and stopping and not timing_proc and (all(flags) or time.time()>=deadline-120):
            if len(done)==len(GROUPS) and (PL/'off_extra.json').exists() and not read(RES/'offline.json').get('extras') and t+180<deadline:
                time.sleep(30)
                continue
            status('complete' if len(done)==len(GROUPS) else 'cutoff','closed_loop',len(done)*500,goal=4500,completed=list(done))
            cpu('rev_stats')
            if (D/'src/report14.py').exists():cpu('report14')
            break
        stamp=(flags,done)
        if (D/'src/report14.py').exists() and (t>=next_report or stamp not in seen):
            cpu('report14')
            seen.add(stamp)
            next_report=t+(45 if t>deadline-1950 else 600)
        if t>deadline and not running and not timing_proc:break
        time.sleep(8 if running else 30)
if __name__=='__main__':main()
