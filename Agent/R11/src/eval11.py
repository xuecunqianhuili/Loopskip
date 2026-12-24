"""R11 synchronous B4 manager. Original logical wave lists, with immutable physical placement."""
import argparse
import contextlib
import fcntl
import signal
import xml.etree.ElementTree as ET
from functools import lru_cache
from common import LOG
from devices import now,env_for
from monitor09 import log
from protocol09 import *
import protocol11 as protocol
from worker11 import follow_parent, controlled_exit, committed, fixed, TIMING


def attempts(case,phase):
    return sorted((LOG/'eval'/case/phase).glob('*/execution.json'))


def assignments(pl,phase):
    """A real controller restart between halves. Start each card once per phase."""
    waves=pl['protocol']['waves']
    repeat=pl['protocol']['repeat']
    assert repeat==[g*62 for g in range(8)]
    if phase=='formal':
        return [(w,'formal') for w in range(500)]
    return [(w,phase if j<4 else ('repeatB' if phase=='repeatA' else 'repeatA')) for j,w in enumerate(repeat)]


def recovery(case):
    for path in sorted((LOG/'eval'/case).glob('*/*/execution.json')):
        rec=read(path)
        if not rec.get('finished'):
            last=max(p.stat().st_mtime_ns for p in path.parent.iterdir() if p.is_file())
            duration=max(rec['elapsed'],(last-int(rec['attempt']))*1.e-9)
            if rec.get('active',False):
                rec['active_s']+=duration-rec['elapsed']
            rec.update(finished=now(),end_ns=last,elapsed=duration,status='ORPHANED',
                       estimation='last manager or worker evidence')
            log(LOG/'eval_orphans.jsonl',rec)
            save(path,rec)


def infrastructure(rc,err):
    if rc<0 or rc==75:
        return True
    return any(s in err for s in ('CUDA out of memory','CUDA error: out of memory','OutOfMemoryError','TimeoutError:','Input/output error',
        'No space left on device','ConnectionResetError:','BrokenPipeError:',
        'CUDA error: device is busy','CUDA error: unspecified launch failure'))


def measure(job):
    # Include all graphics/CUDA processes of this worker group, without
    # attributing any existing user process or another R11 phase to the worker.
    try:
        root=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'],timeout=15))
        gpu={}
        for logical,worker in job['processes'].items():
            i=worker['gpu']
            node=root.findall('gpu')[i]
            assert node.findtext('uuid')==MAP[i]['visible']
            used={}
            for info in node.findall('processes/process_info'):
                pid=int(info.findtext('pid'))
                try:
                    if os.getpgid(pid)!=worker['pid']: continue
                except (ProcessLookupError,PermissionError):
                    continue
                val=info.findtext('used_memory').split()[0]
                if val.isdigit(): used[pid]=int(val)
            total=sum(used.values())
            free=int(node.findtext('fb_memory_usage/free').split()[0])
            delta=worker['free_before_MiB']-free
            worker['max_free_drop_MiB']=max(worker['max_free_drop_MiB'],delta)
            gpu[logical]=dict(gpu=i,processes=used,MiB=total,free=free,free_drop_MiB=delta)
            worker['peak_MiB']=max(worker['peak_MiB'],total)
        log(LOG/'eval_memory.jsonl',dict(case=job['case'],stage=job['stage'],attempt=job['attempt'],utc=now(),gpu=gpu))
    except (OSError,subprocess.SubprocessError,ET.ParseError,ValueError) as exc:
        log(LOG/'eval_memory.jsonl',dict(case=job['case'],stage=job['stage'],attempt=job['attempt'],utc=now(),error=repr(exc)))


@lru_cache(maxsize=520)
def steps(file):
    return sum(row['steps'] for row in read(file)['rows'])


def progress(job,planned,prior,waiting):
    case=job['case']
    files=[wave_path(case,stage,w) for w,stage in planned]
    done=[f for f in files if f.is_file()]
    n=len(done)
    elapsed=job['elapsed']+prior
    job['waves']=n
    save(LOG/'eval_live.json',dict(case=case,stage=job['stage'],utc=now(),completed_waves=n,
        total_waves=len(planned),episodes=n*4,valid_steps=sum(steps(f) for f in done),
        waiting_gpus=sorted({protocol.PHYSICAL[x] for x in waiting}),waiting_workers=sorted(waiting),wall_s=elapsed,eta_s=elapsed*(len(planned)-n)/n if n else None,
        episodes_per_hour=n*4*3600/elapsed if elapsed else None))


def launch(case,phase,pl,meta,lock):
    planned=assignments(pl,phase)
    waiting={}
    for w,stage in planned:
        g=pl['protocol']['waves'][w]['worker']
        if wave_path(case,stage,w).exists():
            committed(case,stage,meta,pl,w)
        else:
            entry=waiting.setdefault(g,dict(stage=stage,waves=[]))
            assert entry['stage']==stage
            entry['waves'].append(w)
    if not waiting: return
    prior=sum(read(p)['elapsed'] for p in attempts(case,phase))
    attempt=str(time.time_ns())
    folder=LOG/'eval'/case/phase/attempt
    folder.mkdir(parents=True,exist_ok=False)
    job=dict(case=case,stage=phase,attempt=attempt,utc=now(),elapsed=0.,active_s=0.,
             manager=os.getpid(),processes={},status='STARTED',ports=[],planned=dict(waiting),signature=meta)
    save(folder/'execution.json',job)
    start=last=time.monotonic()
    procs={}
    next_admit=0.
    try:
        while True:
            stamp=time.monotonic()
            if job.get('active'):
                job['active_s']+=stamp-last
            last=stamp
            if waiting and stamp>=next_admit:
                allowed=list(protocol.eligible())
                log(LOG/'eval_admission.jsonl',dict(case=case,phase=phase,utc=now(),
                     waiting=sorted(waiting),physical=[protocol.PHYSICAL[w] for w in sorted(waiting)],eligible=allowed,attempt=attempt))
                next_admit=stamp+90
                before=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free',
                    '--format=csv,noheader,nounits'],text=True)
                free={a:int(b) for a,b in (r.split(', ') for r in before.strip().splitlines())}
                for g in sorted(list(waiting)):
                    gpu=protocol.PHYSICAL[g]
                    req=read(C/'capacity.json')['required_free_MiB']
                    if gpu not in allowed or free[MAP[gpu]['visible']]<req:continue
                    free[MAP[gpu]['visible']]-=req
                    spec=waiting.pop(g)
                    cmd=[sys.executable,'src/worker11.py',case,spec['stage'],attempt,str(os.getpid())]
                    env=dict(env_for([gpu]),R11_PHASE=phase,R11_WORKER=str(g))
                    with (folder/f'gpu{g}.log').open('xb') as f:
                        worker=subprocess.Popen(cmd,stdout=f,stderr=f,env=env,start_new_session=True,pass_fds=(lock,))
                    procs[g]=worker
                    job['processes'][str(g)]=dict(pid=worker.pid,worker=g,gpu=gpu,cmd=cmd,peak_MiB=0,started=now(),
                          free_before_MiB=free[MAP[gpu]['visible']]+req,max_free_drop_MiB=0)
                    save(folder/'execution.json',job)
                    print(now(),case,phase,g,spec['stage'],'launch',worker.pid,flush=True)
            codes={str(g):proc.poll() for g,proc in procs.items()}
            active=any(rc is None for rc in codes.values())
            job.update(elapsed=time.monotonic()-start,exit_codes=codes,active=active)
            if active: measure(job)
            progress(job,planned,prior,waiting)
            save(folder/'execution.json',job)
            faults=[]
            for g,rc in codes.items():
                if rc in (0,None): continue
                err=(folder/f'gpu{g}.log').read_text(errors='replace')[-10000:]
                faults.append(infrastructure(rc,err))
            if faults:
                job['infrastructure_failure']=all(faults)
                if not all(faults):
                    raise RuntimeError(f'worker error {codes} in {folder}')
                if not active: raise SystemExit(75)
            if not waiting and not active:
                assert job['waves']==len(planned)
                job['status']='COMPLETE'
                break
            time.sleep(3 if active else 10)
    except BaseException as exc:
        job.update(status='INTERRUPTED',reason=repr(exc))
        raise
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError): os.killpg(proc.pid,signal.SIGTERM)
        for proc in procs.values():
            try: proc.wait(15)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError): os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        end=time.monotonic()
        if job.get('active'): job['active_s']+=end-last
        job.update(elapsed=end-start,end_ns=time.time_ns(),finished=now(),
            final_codes={str(g):proc.returncode for g,proc in procs.items()},
            uncommitted=[(w,s) for w,s in planned if not wave_path(case,s,w).is_file()])
        save(folder/'execution.json',job)


def gate(case,pl,meta,lock):
    ids=pl['protocol']['repeat']
    def receipt(w):
        f=wave_path(case,'repeatA',w)
        x=read(f)
        obj=x['execution']
        assert obj['signature']==meta
        phase='repeatA' if w in ids[:4] else 'repeatB'
        job=read(LOG/'eval'/case/phase/obj['attempt']/'execution.json')
        assert job['signature']==meta
        return dict(wave=w,sha256=digest(f),mtime_ns=f.stat().st_mtime_ns,inode=f.stat().st_ino,
                    manager=job['manager'],attempt=obj['attempt'],worker=obj['worker_pid'])
    if any(not wave_path(case,s,w).exists() for w,s in assignments(pl,'repeatA')):
        cmd=[sys.executable,'src/eval11.py','bootstrap',case,str(lock),str(os.getpid())]
        child=subprocess.run(cmd,start_new_session=True,pass_fds=(lock,))
        if child.returncode==75 or child.returncode<0: raise SystemExit(75)
        child.check_returncode()
    before=[receipt(w) for w in ids[:4]]
    launch(case,'repeatB',pl,meta,lock)
    assert before==[receipt(w) for w in ids[:4]]
    after=[receipt(w) for w in ids[4:]]
    for field in ('manager','attempt','worker'):
        assert {r[field] for r in before}.isdisjoint(r[field] for r in after)
    records=[]
    pad=set()
    suites=set()
    for w in ids:
        stages=['repeatA','repeatB']
        ia,ib=(read(wave_path(case,s,w))['execution'] for s in stages)
        assert ia['attempt']!=ib['attempt'] and ia['worker_pid']!=ib['worker_pid']
        assert set(ia['clients']).isdisjoint(ib['clients'])
        a,b=[committed(case,st,meta,pl,w) for st in stages]
        if canonical(fixed(a))!=canonical(fixed(b)):
            diff=[[k for k in x if canonical(x[k])!=canonical(y[k])] for x,y in zip(fixed(a),fixed(b))]
            save(C/f'repeat_{case}_failure_{time.time_ns()}.json',dict(wave=w,differences=diff))
            raise AssertionError(f'non-deterministic wave {w}: {diff}')
        if len(set(r['requests'] for r in a))>1: pad.add(a[0]['gpu'])
        suites.update(r['suite'] for r in a)
        records.append(dict(wave=w,sha256=canonical(fixed(a)),files=[digest(wave_path(case,st,w)) for st in stages],
                     gpu=a[0]['gpu'],attempts=[ia['attempt'],ib['attempt']],workers=[ia['worker_pid'],ib['worker_pid']]))
    assert pad and set(r['gpu'] for r in records)==set(protocol.PHYSICAL)
    assert len(ids)==len(records)==8 and suites==set(SUITES)
    atomic(C/f'repeat_{case}.json',dict(status='PASS',spec=meta,waves=records,padding_gpus=sorted(pad),
              differences=0,excluded_from_formal=64,ignored=list(TIMING)))
    atomic(C/f'restart_{case}.json',dict(status='PASS',case=case,stage='repeatA',preserved=before,resumed=after,
            recovered=4,new=4,overwritten=0,protocol_sha256=pl['protocol_sha256'],
            full_repeats=2,excluded_from_formal=64,repeat_sha256=digest(C/f'repeat_{case}.json')))
    atomic(C/f'G3_{case}.json',dict(status='PASS',spec=meta,excluded_from_formal=64,differences=0,
          repeat_sha256=digest(C/f'repeat_{case}.json'),restart_sha256=digest(C/f'restart_{case}.json')))


def historical(meta,path):
    """Cross-check every R09 C3 trajectory, independently of its score. No reuse."""
    seed=meta['noise_seed']
    prior=ROOT/'Agent/R09'
    name=f'C_{seed}'
    old=prior/'results'/name/'episodes.jsonl'
    run=read(old.parent/'run.json')
    audit=read(prior/'checks/final_validation.json')
    assert audit['status']=='PASS' and audit['episodes_sha256'][name]==run['episodes_sha256']==digest(old)
    assert audit['protocol_sha256']==run['protocol_sha256']=='98321d9714caf2ab5d127208f51ca2ae8b85e8538780508295b9f10c08b3b08c'
    assert all(run[k]==meta[k] for k in ('model_sha256','noise_sha256','noise_seed','env_seed'))
    changed=[]
    count=0
    success=long_success=0
    excluded=('case','model','protocol_sha256','request_ms','batch_ms','wall_s','gpu','uuid','pci','egl','topology_sha256')
    with path.open() as f,old.open() as g:
        for new,ref in zip(f,g,strict=True):
            a,b=json.loads(new),json.loads(ref)
            fields=sorted(k for k in b if k not in excluded and a[k]!=b[k])
            assert key(a)==key(b)
            assert b['gpu']==b['worker'] and b['topology_sha256']==protocol.TOPO and a['gpu']==protocol.PHYSICAL[b['worker']]
            count+=1
            success+=b['success']
            long_success+=b['success'] and b['suite']=='libero_10'
            if fields: changed.append(dict(key=list(key(a)),fields=fields))
    assert count==2000 and (success,long_success)=={42:(1946,472),43:(1935,466)}[seed]
    rec=dict(status='DRIFT' if changed else 'PASS',historical=str(old),cases=count,differences=len(changed),
             ignored=list(excluded),changes=changed,old_success=success,old_long=long_success,
             historical_sha256=run['episodes_sha256'],measured_sha256=digest(path),reused=False,
             reason='R09 wall_s includes reset, stabilization and result handling')
    atomic(C/f'history_{meta["case"]}.json',rec)
    print(now(),meta['case'],'historical mismatches',len(changed),flush=True)


def publish(case,meta,pl):
    folder=RESULTS/case
    path=folder/'episodes.jsonl'
    wave_hashes={}
    seen=set()
    peak=reserved=0.
    tmp=folder/f'episodes.{time.time_ns()}.tmp'
    with tmp.open('xb') as f:
        for w in range(500):
            wave=wave_path(case,'formal',w)
            current=committed(case,'formal',meta,pl,w)
            if w in pl['protocol']['repeat']:
                ref=committed(case,'repeatA',meta,pl,w)
                assert canonical(fixed(current))==canonical(fixed(ref)),(case,w,'G3 drift')
            for r in current:
                assert key(r) not in seen
                seen.add(key(r))
                f.write((json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode())
            wave_hashes[wave.name]=digest(wave)
            x=read(wave)
            peak=max(peak,x['peak_GiB'])
            reserved=max(reserved,x['reserved_GiB'])
        f.flush()
        os.fsync(f.fileno())
    assert seen=={(s,t,e) for s in SUITES for t in range(10) for e in range(50)}
    if path.exists(): assert digest(tmp)==digest(path)
    else: os.link(tmp,path)
    tmp.unlink()
    fd=os.open(folder,os.O_DIRECTORY|os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
    if case in ('C3_S42','C3_S43'): historical(meta,path)
    files=attempts(case,'formal')
    jobs=[read(p) for p in files]
    elapsed=sum(r['active_s'] for r in jobs)
    total=(max(r['end_ns'] for r in jobs)-int(files[0].parent.name))*1.e-9
    assert total>0 and elapsed>0
    observed=max((worker['peak_MiB'] for job in jobs for worker in job['processes'].values()),default=0)
    run=dict(**meta,episodes=2000,waves=500,peak_GiB=peak,reserved_GiB=reserved,nvml_peak_MiB=observed,
             wall_s=elapsed,reused=False,attempts=[str(p.relative_to(OUT)) for p in files],
             episodes_per_hour=7200000/elapsed,episodes_sha256=digest(path),full_elapsed_s=total,
             full_episodes_per_hour=7200000/total,wave_sha256=wave_hashes,
             G3_sha256=digest(C/f'G3_{case}.json'))
    atomic(folder/'run.json',run)
    print(now(),case,'verified 2000 episodes',run['episodes_sha256'],flush=True)


def prerequisites(case,pl):
    assert case in protocol.CASES
    meta=protocol.spec(case,pl)
    assert read(C/f'gates_{meta["model"]}.json')['status']=='PASS'
    if meta['noise_seed']==43:
        target=OUT/'plans/selection_42.json'
        assert digest(target)==target.with_suffix('.sha256').read_text().split()[0]
    return meta


def main():
    assert Path(sys.executable).resolve()==Path(os.environ['EASY']).resolve()
    assert Path.cwd()==OUT and os.getenv('WAM_HARNESS_RECORDINGS')==str(REC)
    assert not os.getenv('CUBLAS_WORKSPACE_CONFIG')
    signal.signal(signal.SIGTERM,controlled_exit)
    path=OUT/'runtime/eval.lock'
    if sys.argv[1:2]==['bootstrap']:
        _,_,case,fd,ppid=sys.argv
        fd=int(fd)
        follow_parent(int(ppid))
        assert os.fstat(fd).st_ino==path.stat().st_ino
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pl=protocol.verified()
        meta=prerequisites(case,pl)
        assert meta==read(RESULTS/case/'spec.json')
        launch(case,'repeatA',pl,meta,fd)
        return
    parser=argparse.ArgumentParser()
    parser.add_argument('case',choices=protocol.CASES)
    args=parser.parse_args()
    case=args.case
    with path.open('a+') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit(75)
        lock.seek(0)
        lock.truncate()
        json.dump(dict(case=case,pid=os.getpid(),utc=now()),lock)
        lock.flush()
        os.fsync(lock.fileno())
        recovery(case)
        pl=protocol.verified()
        meta=prerequisites(case,pl)
        folder=RESULTS/case
        atomic(folder/'spec.json',meta)
        gate(case,pl,meta,lock.fileno())
        if not (folder/'run.json').exists():
            launch(case,'formal',pl,meta,lock.fileno())
            publish(case,meta,pl)
        run=read(folder/'run.json')
        assert all(run[k]==v for k,v in meta.items()) and run['episodes']==2000
        assert digest(folder/'episodes.jsonl')==run['episodes_sha256']
        assert digest(C/f'G3_{case}.json')==run['G3_sha256']
        assert run['wave_sha256']=={f.name:digest(f) for f in (REC/case).glob('wave_*.json')}


if __name__=='__main__':
    main()
