"""R10F work queue. Never split a B4 wave or reassign its four environments."""
from dynlaunch import *
from collections import deque
from wavequeue import Locality
LAUNCHER_SHA=digest(__file__)
QUEUE_SHA=digest(OUT/'src/wavequeue.py')
import contextlib
class Descriptor:
    def __init__(self,fd):self.fd=fd
    def fileno(self):return self.fd
def previous(case,stage,ids,pl,meta):
    saved={}
    for w in ids:
        file=dy.wave_path(case,stage,w)
        if not file.exists():continue
        dy.committed(case,stage,meta,pl,w)
        entry=read(file)['execution']
        job=read(LOG/'eval'/case/stage/entry['attempt']/'execution.json')
        assert job['adapter_sha256']==read(dy.EVAL_PLAN)['adapter_sha256']
        k=str(entry.get('physical',entry['topology'])['worker'])
        assert job['processes'][k]['pid']==entry['worker_pid'] and w in job['planned'][k]
        if 'physical' in entry:
            g=entry['physical']['gpu']
            assert good(g) and job['transfer_sha256'][k]==digest(C/f'transfer_gpu{g}.json')
        saved[str(w)]=digest(file)
    return saved
def select(devs,stage,n):
    eligible=sorted([d for d in devs if d['free_MiB']>=MIN and good(d['gpu'])],key=lambda d:(-d['free_MiB'],d['gpu']))
    keys=[(d['gpu'],str(d['gpu'])) for d in eligible]
    if stage=='repeatB':
        keys.extend((d['gpu'],str(d['gpu'])+'.1') for d in eligible if d['free_MiB']>=24576)
    if os.getenv('R10F_G4_SINGLE'):
        keys=[v for v in keys if v[0]==int(os.environ['R10F_G4_SINGLE'])]
    return keys[:min(n,11)]
def assign(case,stage,ids,pl,fd):
    meta=read(dy.RESULTS/case/'spec.json')
    ids=list(ids)
    assert stage in ('repeatA','repeatB','formal')
    if stage=='formal':
        assert ids==list(range(500)) and read(C/f'restart_{case}.json')['status']=='PASS'
        assert read(C/f'repeat_{case}.json')['status']=='PASS'
    else:assert ids==pl['protocol']['repeat'] or (stage=='repeatA' and ids==pl['protocol']['repeat'][:4])
    saved=previous(case,stage,ids,pl,meta)
    queue=deque(w for w in ids if str(w) not in saved)
    if not queue:return
    local=Locality(pl['protocol']['waves'])
    lk=Descriptor(fd)
    devs=resources()
    new=[d for d in devs if d['free_MiB']>=MIN and not good(d['gpu'])]
    if new and not os.getenv('R10F_G4_SINGLE'):
        transfer(pl,lk,new);devs=resources()
    choices=select(devs,stage,len(queue))
    log('dynamic_admission.jsonl',dict(utc=now(),case=case,stage=stage,devices=devs,selected=choices,required=MIN))
    if not choices:raise SystemExit(75)
    prior=ef.span(case,stage)
    folder,j=stamp(case,stage)
    j.update(preserved=saved,admission=devs,launcher_sha256=LAUNCHER_SHA,queue_sha256=QUEUE_SHA,assignments=[],waiting=[])
    executing={};exited={};ps={};bad={};receipts={}
    companion=[]
    last_probe=0.
    capacity={d['gpu']:d['free_MiB'] for d in devs}
    def check_free(g,refresh=False):
        nonlocal last_probe,capacity
        if refresh or time.monotonic()-last_probe>=3:
            values=resources()
            capacity={d['gpu']:d['free_MiB'] for d in values}
            last_probe=time.monotonic()
        return capacity[g]
    def new_key(g):
        if str(g) not in ps:return str(g)
        return next(str(g)+'.'+str(i) for i in range(1,len(ps)+2) if str(g)+'.'+str(i) not in ps)
    def active_keys(g):
        return [k for k in executing if j['processes'][k]['gpu']==g]
    tick=time.monotonic()
    def add(g,k):
        assert good(g) and k not in ps
        j['transfer_sha256'][k]=digest(C/f'transfer_gpu{g}.json')
        ps[k]=spawn(g,k,j,folder,lk,tick)
        executing[k]='loading'
    def take(k,x):
        if queue:
            g=j['processes'][k]['gpu']
            free=check_free(g)
            # Allow for the four EGL clients still to appear before the first true step.
            needed=5376 if executing[k]=='loading' else 2458
            if free<needed:
                j.setdefault('drains',[]).append(dict(sec=time.monotonic()-tick,key=k,free=free,needed=needed))
                executing[k]='finishing'
                x.send(-1)
                return
            w=local.pop(k,queue,executing) if stage=='formal' else queue.popleft()
            if w is None:
                executing[k]='finishing'
                x.send(-1)
                return
            assert not dy.wave_path(case,stage,w).exists()
            executing[k]=w
            j['planned'][k].append(w)
            j['assignments'].append(dict(wave=w,worker=k,sec=time.monotonic()-tick))
            save(folder/'execution.json',j)
            x.send(w)
        else:executing[k]='finishing';x.send(-1)
    def progress():
        j.update(elapsed=time.monotonic()-tick,exit_codes=exited,active=executing)
        j['waves']=ef.progress(case,stage,ids,j['elapsed']+prior)
        save(folder/'execution.json',j)
        if stage=='formal':
            info=read(LOG/'eval_live.json')
            info.update(active_workers=len(executing),assigned=len(j['assignments']),remaining_unassigned=len(queue),physical_devices={k:v['gpu'] for k,v in j['processes'].items()})
            save(LOG/'eval_live.json',info)
            print(now(),case,j['waves'],'/ 500',len(executing),'workers',round(info['episodes_per_hour'],2),'episodes/h')
    try:
        for g,k in choices:add(g,k)
        if stage=='repeatA' and case=='F3_43' and len(ids)==8 and not os.getenv('R10F_G4_SINGLE'):
            # Unused eligible cards can finish other groups' outstanding first-half selfchecks.
            idle=[(g,k) for g,k in select(devs,stage,8) if k not in ps]
            pending=[case2 for case2 in dy.CASES[4:] if sum(not dy.wave_path(case2,'repeatA',w).is_file() for w in ids[:4])==1]
            for target,(g,k) in zip(pending,idle):
                ef.atomic(dy.RESULTS/target/'spec.json',dy.spec(target,pl))
                cmd=[sys.executable,'src/dynpool.py','first',target,str(fd)]
                companion.append(subprocess.Popen(cmd,pass_fds=(fd,),start_new_session=True,env=dict(os.environ,R10F_G4_SINGLE=str(g))))
        last=0;admit=time.monotonic()
        while executing:
            for k in list(executing):
                p,x=ps[k]
                rc=p.poll()
                if rc is not None:
                    exited[k]=rc;x.close()
                    j['processes'][k]['end_s']=time.monotonic()-tick
                    w=executing.pop(k)
                    if rc or w!='finishing':
                        err=(folder/f'gpu{k}.log').read_text(errors='replace')[-6000:]
                        if not ef.infrastructure(rc,err):raise RuntimeError((k,rc,w,err))
                        bad[k]=dict(code=rc,wave=w,reason=err)
                        j['infrastructure_failure']=True;j['faults']=bad
                        if isinstance(w,int) and not dy.wave_path(case,stage,w).exists():queue.appendleft(w)
                    continue
                if executing[k]=='finishing':continue
                if x.poll(0):
                    try:a,b=x.recv()
                    except EOFError:continue
                    if a=='ready':assert executing[k]=='loading' and b==j['processes'][k]['gpu']
                    else:
                        assert a=='completed' and executing[k]==b
                        pth=dy.wave_path(case,stage,b)
                        assert pth.exists() and b not in receipts
                        receipts[b]=digest(pth)
                    take(k,x)
                    if stage=='formal' and a=='completed' and len(queue)>=30 and len(executing)<11:
                        g=j['processes'][k]['gpu']
                        if isinstance(executing[k],int) and len(active_keys(g))==1 and len(j['planned'][k])==2:
                            free=check_free(g,True)
                            if free>=14848:
                                sibling=new_key(g)
                                j.setdefault('added',[]).append(dict(key=sibling,gpu=g,utc=now(),free=free,threshold=14848))
                                add(g,sibling)
            if time.monotonic()-last>(15 if stage=='formal' else 5):
                progress();last=time.monotonic()
            if stage=='formal' and len(queue)>20 and time.monotonic()-admit>=65 and executing:
                admit=time.monotonic();devs=resources()
                possible=[d for d in devs if d['free_MiB']>=MIN and not active_keys(d['gpu'])]
                j.setdefault('resamples',[]).append(dict(utc=now(),devices=devs))
                untested=[d for d in possible if not good(d['gpu'])]
                if untested and not j.get('transfer_in_progress'):
                    # Companion uses its own private validation path, never touches the group's work queue.
                    cmd=[sys.executable,'src/dynpool.py','late',str(fd),','.join(str(d['gpu']) for d in untested)]
                    with (folder/'late.log').open('ab') as stream:
                        late=subprocess.Popen(cmd,pass_fds=(fd,),stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    j['transfer_in_progress']=dict(pid=late.pid,cmd=cmd)
                if j.get('transfer_in_progress') and late.poll() is not None:
                    assert late.returncode==0
                    j['late_validation']=j.pop('transfer_in_progress')
                for g,k in select(possible,stage,len(queue)):
                    if len(executing)>=11:break
                    key=new_key(g)
                    j.setdefault('added',[]).append(dict(key=key,gpu=g,free=devs[g]['free_MiB'],utc=now(),threshold=MIN))
                    add(g,key)
                # A previously busy card can host a second worker after its first worker has settled.
                for d in sorted(devs,key=lambda d:-d['free_MiB']):
                    if len(executing)>=11:break
                    g=d['gpu'];keys=active_keys(g)
                    if len(keys)!=1 or d['free_MiB']<14848:continue
                    if not isinstance(executing[keys[0]],int) or len(j['planned'][keys[0]])<2:continue
                    key=new_key(g)
                    j.setdefault('added',[]).append(dict(key=key,gpu=g,free=d['free_MiB'],utc=now(),threshold=14848))
                    add(g,key)
            time.sleep(.04)
        progress()
        if queue:raise SystemExit(75)
        assert j['waves']==len(ids)
        assert all(digest(dy.wave_path(case,stage,int(i)))==h for i,h in saved.items())
        assert all(digest(dy.wave_path(case,stage,i))==h for i,h in receipts.items())
        j['status']='COMPLETE'
    except BaseException as exc:
        j.update(status='INTERRUPTED',reason=repr(exc));raise
    finally:
        for p,x in ps.values():
            x.close()
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError):os.killpg(p.pid,signal.SIGTERM)
        for p,x in ps.values():
            try:p.wait(12)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):os.killpg(p.pid,signal.SIGKILL)
                p.wait()
        if j.get('transfer_in_progress'):late.wait()
        codes=[proc.wait() for proc in companion]
        if codes:j.update(prefetch_status=codes)
        j.update(elapsed=time.monotonic()-tick,finished=now(),final_codes={k:p.returncode for k,(p,x) in ps.items()},
              uncommitted=[w for w in ids if not dy.wave_path(case,stage,w).exists()])
        save(folder/'execution.json',j)
        assert all(code in (0,75) or code<0 for code in codes),codes
def main():
    assert Path(sys.executable).resolve()==Path(os.environ['EASY']).resolve()
    signal.signal(signal.SIGTERM,ef.controlled_exit)
    ef.launch=assign
    mode=sys.argv[1]
    if mode=='late':
        ids=list(map(int,sys.argv[3].split(',')))
        transfer(dy.verified(),Descriptor(int(sys.argv[2])),[r for r in resources() if r['gpu'] in ids])
        return
    case=sys.argv[2];assert case in dy.CASES
    if mode=='first':
        pl=dy.verified();assign(case,'repeatA',pl['protocol']['repeat'][:4],pl,int(sys.argv[3]))
        return
    with (RUN/'eval.lock').open('a+') as lk:
        ef.claim(lk);ef.recover_orphans()
        pl=seal()
        ef.atomic(dy.RESULTS/case/'spec.json',dy.spec(case,pl))
        assert mode=='case'
        for prior in dy.CASES[:dy.CASES.index(case)]:assert read(C/f'G4_{prior}.json')['status']=='PASS'
        first=pl['protocol']['repeat'][:4]
        if case=='C3_42' and not all(dy.wave_path(case,'repeatA',w).exists() for w in first):
            todo=[z for z in dy.CASES if sum(not dy.wave_path(z,'repeatA',w).exists() for w in first)==1]
            cards=select(resources(),'repeatA',len(todo))
            processes=[]
            for target,(g,_) in zip(todo,cards):
                ef.atomic(dy.RESULTS/target/'spec.json',dy.spec(target,pl))
                cmd=[sys.executable,'src/dynpool.py','first',target,str(lk.fileno())]
                proc=subprocess.Popen(cmd,start_new_session=True,pass_fds=(lk.fileno(),),env=dict(os.environ,R10F_G4_SINGLE=str(g)))
                processes.append(proc)
            statuses=[proc.wait() for proc in processes]
            assert all(code in (0,75) for code in statuses),statuses
        if not all(dy.wave_path(case,'repeatA',w).exists() for w in first):
            cmd=[sys.executable,'src/dynpool.py','first',case,str(lk.fileno())]
            r=subprocess.run(cmd,start_new_session=True,pass_fds=(lk.fileno(),))
            if r.returncode:raise SystemExit(75 if r.returncode==75 or r.returncode<0 else r.returncode)
        assert all(dy.wave_path(case,'repeatA',w).exists() for w in first)
        ef.run_case(case,lk.fileno())
if __name__=='__main__':main()
