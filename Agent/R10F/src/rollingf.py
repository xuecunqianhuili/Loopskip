"""Allow launch times to differ per worker. Preserve the exact signed inference worker and all 500 mappings."""
from common import *
from launch10 import RUN,invoke,log as log_command
from monitor09 import resources
from devices import now
import time,fcntl,signal,subprocess,contextlib
def waiting():
    if not read(LOG/'stagef.json')['stage'].startswith(('WAIT_EVAL_','WAIT_HISTORY')):return
    d=read(OUT/'plans/design.json')
    for case in d['reference']+d['formal']:
        if (C/f'G4_{case}.json').exists():continue
        if (OUT/f'results/{case}/run.json').exists():return
        if not (C/f'restart_{case}.json').exists():return
        if case in d['reference']:
            if not (C/f'reuse_{case}.json').exists() or read(C/f'reuse_{case}.json')['reused']:return
        return case
def eligible(pl,case):
    assert len(pl['protocol']['waves'])==500
    done={int(p.stem.split('_')[1]) for p in (OUT/'recordings'/case).glob('wave_*.json')}
    need={w['gpu'] for w in pl['protocol']['waves'] if w['wave'] not in done}
    return sorted(need.intersection(resources()['eligible']))
def start(case,ef,lk,pl):
    assert case in ef.CASES
    adapter=read(ef.EVAL_PLAN)['adapter_sha256']
    assert read(C/'eval_prepared.json')['plan_sha256']==digest(ef.EVAL_PLAN)
    for name in ef.CASES[:ef.CASES.index(case)]:
        passed=read(C/f'G4_{name}.json')
        assert passed['status']=='PASS' and passed['cases'][name]['run_sha256']==digest(ef.RESULTS/name/'run.json')
    meta=ef.spec(case,pl)
    assert meta==read(ef.RESULTS/case/'spec.json')
    gate=read(C/f'repeat_{case}.json')
    restart=read(C/f'restart_{case}.json')
    assert restart['status']=='PASS' and restart['repeat_sha256']==digest(C/f'repeat_{case}.json')
    assert gate['status']=='PASS' and gate['spec']==meta and gate['differences']==0 and gate['excluded_from_formal']==64
    assert gate['padding_gpus']==list(range(8))
    for i in pl['protocol']['repeat']:
        a,b=[[ef.strip_times(r) for r in ef.committed(case,s,meta,pl,i)] for s in ('repeatA','repeatB')]
        assert a==b
    if case in ef.HISTORY:assert read(C/f'reuse_{case}.json')['reused'] is False
    stage='formal';waves=pl['protocol']['waves']
    saved={}
    for i in range(500):
        file=ef.wave_path(case,stage,i)
        if not file.exists():continue
        ef.committed(case,stage,meta,pl,i)
        x=read(file)['execution']
        assert x['signature']==meta and x['topology']==pl['protocol']['topology'][waves[i]['worker']]
        record=read(LOG/'eval'/case/stage/x['attempt']/'execution.json')
        assert record['adapter_sha256']==adapter and i in record['planned'][str(waves[i]['gpu'])]
        saved[str(i)]=digest(file)
    pending={w['gpu'] for w in waves if str(w['wave']) not in saved}
    first=sorted(pending.intersection(resources()['eligible']))
    if not first:return
    ef.admit(first,case+'_formal')
    if set(first)==pending:
        return ef.launch(case,stage,range(500),pl,lk.fileno())
    prior=ef.span(case,stage)
    attempt=str(time.time_ns())
    folder=LOG/'eval'/case/stage/attempt
    folder.mkdir(parents=True,exist_ok=False)
    job=dict(case=case,stage=stage,attempt=attempt,utc=now(),elapsed=0.,processes={},status='STARTED',manager=os.getpid(),preserved=saved,
        adapter_sha256=adapter,ports=[],planned={},launcher_sha256=digest(__file__),admission='individual time, fixed worker and waves',
        gate_sha256=digest(C/f'restart_{case}.json'),admissions=[])
    start_time=time.monotonic()
    procs={}
    def add(ids):
        assert set(ids)<=pending
        job['admissions'].append(dict(gpus=ids,sec=time.monotonic()-start_time,utc=now()))
        for g in ids:
            assigned=[w['wave'] for w in waves if w['gpu']==g and str(w['wave']) not in saved]
            assert assigned and g not in procs
            cmd=[sys.executable,'src/workerf.py',case,stage,attempt,str(os.getpid())]
            with (folder/f'gpu{g}.log').open('xb') as f:
                start_s=time.monotonic()-start_time
                p=subprocess.Popen(cmd,stdout=f,stderr=f,env=ef.env_for([g]),start_new_session=True,pass_fds=(lk.fileno(),))
            procs[g]=p
            job['planned'][str(g)]=assigned
            job['processes'][str(g)]=dict(pid=p.pid,cmd=cmd,utc=now(),start_s=start_s)
            pending.remove(g)
            save(folder/'execution.json',job)
    print(now(),case,'start fixed workers',first,'assigned pending',sorted(pending-set(first)),flush=True)
    try:
        add(first)
        last=time.monotonic()
        while True:
            codes={str(g):p.poll() for g,p in procs.items()}
            for g,rc in codes.items():
                if rc is not None:job['processes'][g].setdefault('end_s',time.monotonic()-start_time)
            job.update(elapsed=time.monotonic()-start_time,exit_codes=codes,waiting=sorted(pending))
            job['waves']=ef.progress(case,stage,range(500),job['elapsed']+prior)
            save(folder/'execution.json',job)
            if any(rc not in (0,None) for rc in codes.values()):
                faults=[]
                for g,rc in codes.items():
                    if rc in (None,0):continue
                    err=(folder/f'gpu{g}.log').read_text(errors='replace')[-10000:]
                    faults.append(ef.infrastructure(rc,err))
                job.update(infrastructure_failure=all(faults))
                if faults and all(faults):raise SystemExit(75)
                raise RuntimeError(f'Genuine evaluation fault {codes} in {folder}')
            if all(rc==0 for rc in codes.values()):
                assert all(digest(ef.wave_path(case,stage,int(i)))==h for i,h in saved.items())
                assert job['waves']==len(saved)+sum(map(len,job['planned'].values()))
                job['status']='COMPLETE'
                print(now(),case,'committed',job['waves'],'of 500 waves. Remaining GPUs',sorted(pending),flush=True)
                break
            if pending and time.monotonic()-last>=60:
                k=resources()
                ef.log(LOG/'eval_admission.jsonl',dict(label=case+'_later',requested=sorted(pending),resources=k))
                last=time.monotonic()
                ids=sorted(pending.intersection(k['eligible']))
                if ids:
                    print(now(),'adding',ids,flush=True)
                    add(ids)
            time.sleep(5)
    except BaseException as exc:
        job.update(status='INTERRUPTED',reason=repr(exc));raise
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):os.killpg(proc.pid,signal.SIGTERM)
        for proc in procs.values():
            try:proc.wait(15)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        for v in job['processes'].values():v.setdefault('end_s',time.monotonic()-start_time)
        job.update(elapsed=time.monotonic()-start_time,finished=now(),final_codes={str(g):p.returncode for g,p in procs.items()},
            uncommitted=[w for w in range(500) if not ef.wave_path(case,stage,w).exists()])
        save(folder/'execution.json',job)
def manager():
    import evalf as ef
    with (RUN/'eval.lock').open('a+') as lk:
        ef.claim(lk)
        ef.recover_orphans()
        pl=ef.verified()
        case=waiting()
        if not case:return
        assert (OUT/'plans/rolling.sha256').read_text().split()[0]==digest(__file__)
        signal.signal(signal.SIGTERM,ef.controlled_exit)
        start(case,ef,lk,pl)
def monitor():
    with (RUN/'rolling.lock').open('a+') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pl=read(OUT/'plans/waves.json')
        while not (C/'G4.json').exists():
            if read(LOG/'stagef.json')['stage'] in ('BLOCKED','COMPLETE'):return
            case=waiting()
            if case and eligible(pl,case):
                e=os.environ.copy();e.pop('CUBLAS_WORKSPACE_CONFIG',None)
                result=invoke([e['EASY'],'src/rollingf.py','dispatch'],e,'B4_'+case,lk.fileno())
                if result not in (0,75):raise RuntimeError(f'{case} exit {result}')
            time.sleep(61)
if __name__=='__main__':
    if sys.argv[1:]==['dispatch']:manager()
    elif sys.argv[1:]==['monitor']:monitor()
    else:print(waiting())
