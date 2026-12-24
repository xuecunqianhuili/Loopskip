"""Work-conserving queue over the immutable R10F logical wave schedule."""
from proto14 import *
import replay
import protocolf
from wavequeue import Locality
from status14 import bj,write,status
from multiprocessing import Pipe
from collections import deque
import fcntl,subprocess,traceback,signal
free_min=10800
background={}
cool={}
def available(g):
    with open(D/f'runtime/gpu{g}.lock','a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        return True
def check_replay():
    protocolf.EXPECTED_TRACE=replay.EXPECTED_TRACE
    fn=CHECK/'replay_F150.json'
    if fn.exists():
        items=read(fn)['evidence']
        assert [replay.compare(x['gpu'],x['wave']) for x in items]==items
        return True
    items=[]
    for w in REPEATS:
        for g in IDS:
            if replay.receipt(g,w).exists():
                items.append(replay.compare(g,w))
                break
    if len(items)!=8:return False
    if not (CHECK/'rev_history.json').exists():return False
    assert read(CHECK/'rev_history.json')['status']=='PASS'
    atomic(fn,dict(status='PASS',evidence=items,episodes=32,history_sha256=digest(CHECK/'rev_history.json'),
        missing=['explicit steps_slots','non-RGB observation hash per plan'],spec=replay.meta))
    return True
def scan():
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=20)
    dev={}
    for line in lines.splitlines():
        i,u,m,r,t=line.split(', ')
        g=int(i)
        if g not in IDS or MAP[g]['visible']!=u:continue
        try:dev[g]=dict(uuid=u,free=int(m),util=int(r),temp=int(t))
        except ValueError:continue
    log(LOGS/'capacity.jsonl',dict(utc=now(),devices=dev,load=os.getloadavg()))
    return dev
def launch(cmd,output,g=None,**kwargs):
    with output.open('a') as f:
        proc=subprocess.Popen([sys.executable,*map(str,cmd)],env=env_for([g]) if g is not None else os.environ.copy(),
            stdout=f,stderr=subprocess.STDOUT,start_new_session=True,**kwargs)
    log(LOGS/'processes.jsonl',dict(start=now(),pgid=proc.pid,argv=list(map(str,cmd)),log=str(output),gpu=g))
    return proc
def service(dev,inuse,request=True):
    protocolf.EXPECTED_TRACE=replay.EXPECTED_TRACE
    for g,proc in list(background.items()):
        rc=proc.poll()
        if rc is not None:
            del background[g]
            if rc:cool[g]=time.time()+180
            log(LOGS/'replay_workers.jsonl',dict(end=now(),gpu=g,pid=proc.pid,rc=rc))
    candidates=[]
    for g,d in sorted(dev.items(),key=lambda x:-x[1]['free']):
        if g in background or g in inuse or d['free']<free_min or d['temp']>=83 or time.time()<cool.get(g,0) or not available(g):continue
        if (CHECK/f'gpu{g}.json').exists():
            replay.gate(g)
            candidates.append(g)
        elif request:
            extra=[]
            if not (CHECK/'replay_F150.json').exists() and not background:
                extra=[w for w in REPEATS[2:] if not any(replay.receipt(i,w).exists() for i in IDS)]
            background[g]=launch(['src/replay.py',g,0,62,*extra],LOGS/f'transfer_{g}_{time.time_ns()}.log',g)
    return candidates
def assigned(case,g):
    alloc=D/'runtime/owners.json'
    return alloc.exists() and read(alloc).get(str(g))==case

def group(m,stage,ids):
    case=m['case']
    ids=list(ids)
    todo=deque()
    for w in ids:
        if target(case,stage,w).exists():checked(m,stage,w)
        else:todo.append(w)
    if not todo:return
    attempt=str(time.time_ns())
    folder=LOGS/case/stage/attempt
    folder.mkdir(parents=True)
    start=time.time()
    j=dict(case=case,stage=stage,signature=m,start=start,pgid=os.getpgrp(),saved=[w for w in ids if w not in todo],workers={},assignments=[],errors=[])
    prior=[read(f) for f in folder.parent.glob('*/session.json')]
    net=sum(x['net_s'] for x in prior)
    wait=sum(x['wait_s'] for x in prior)
    last,active_s,waiting_s=start,0.,0.
    ps,active={},{}
    last_scan=last_status=0
    local=Locality(P['waves'])
    dev={}
    def progress():
        nonlocal last_status
        j.update(net_s=active_s,wait_s=waiting_s,last=time.time(),active=active,committed=sum(target(case,stage,w).exists() for w in ids))
        write(folder/'session.json',j)
        status(stage,case,j['committed'],ps,net+active_s,wait+waiting_s,len(ids),running=active,attempt=attempt,errors=len(j['errors']))
        print(bj(),case,stage,j['committed'],'/',len(ids),active,flush=True)
        last_status=time.time()
    def add(g):
        x,y=Pipe()
        output=folder/f'gpu{g}.log'
        p=launch(['src/worker14.py',case,stage,attempt,os.getpid(),y.fileno()],output,g,pass_fds=[y.fileno()])
        y.close()
        active[g]='loading'
        ps[g]=(p,x)
        j['workers'][str(p.pid)]=dict(gpu=g,start=time.time(),before=dev[g])
    def dispatch(g,x):
        w=None
        if todo and assigned(case,g) and dev.get(g,{}).get('free',0)>=(4740 if active[g]=='loading' else 1300) and dev[g]['temp']<84:
            w=local.pop(g,todo,active) if stage=='formal' else todo.popleft()
        if w is None:
            active[g]='draining'
            x.send(-1)
        else:
            assert not target(case,stage,w).exists()
            active[g]=w
            j['assignments'].append(dict(worker=ps[g][0].pid,device=g,wave=w,start=time.time(),free=dev[g]['free']))
            x.send(w)
    progress()
    try:
        while todo or ps:
            t=time.time()
            if ps:active_s+=t-last
            else:waiting_s+=t-last
            last=t
            if t-last_scan>=(12 if ps else 4) or not dev:
                dev=scan()
                last_scan=t
                if not (CHECK/'replay_F150.json').exists():check_replay()
                if todo:
                    ready=service({g:d for g,d in dev.items() if assigned(case,g)},ps,request=False)
                    loading=sum(v=='loading' for v in active.values())
                    if stage!='formal' or len(todo)>6 or not ps:
                        for g in ready[:max(0,len(todo)-loading)]:
                            if stage=='formal' and len(todo)<10*len(ps) and ps:break
                            add(g)
                progress()
            for g,(proc,x) in list(ps.items()):
                rc=proc.poll()
                if rc is not None:
                    w=active.pop(g)
                    del ps[g]
                    x.close()
                    j['workers'][str(proc.pid)].update(end=time.time(),rc=rc)
                    if rc or w!='draining':
                        err=(folder/f'gpu{g}.log').read_text(errors='replace')[-3200:]
                        record=dict(time=now(),case=case,stage=stage,attempt=attempt,gpu=g,rc=rc,wave=w,log=err)
                        j['errors'].append(record)
                        log(LOGS/'failures.jsonl',record)
                        cool[g]=time.time()+150
                        progress()
                        if 'verify_card(policy,g)' in err and 'AssertionError' in err:
                            write(D/f'runtime/quarantine{g}.json',record)
                            continue
                        if rc not in (-9,-15,-11,75) and not any(s in err.lower() for s in ('out of memory','egl_bad_alloc','broken pipe','device is busy','egl_not_initialized','connectionreseterror','cuda error: unknown error','cuda-capable device','device is not ready','eoferror','blockingioerror')):
                            raise RuntimeError(record)
                        if type(w)==int:
                            if target(case,stage,w).exists():checked(m,stage,w)
                            else:todo.appendleft(w)
                    elif todo and assigned(case,g):cool[g]=time.time()+20
                    continue
                if active[g]!='draining' and x.poll():
                    try:value=x.recv()
                    except EOFError:continue
                    if value==-2:assert active[g]=='loading'
                    else:
                        assert value==active[g]
                        entry=checked(m,stage,value)
                        assert entry['execution']['worker_pid']==proc.pid
                        dev[g]['free']=entry['memory_free_MiB']
                    dispatch(g,x)
                    progress()
            time.sleep(0.25 if ps else (4 if todo else 0))
    finally:
        progress()
        for g,(proc,x) in ps.items():x.close()
    assert all(target(case,stage,w).exists() for w in ids)
