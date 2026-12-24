"""Same-slot immediate recovery for a dead hardware worker while its peers are still active.
Use only under the joining supervisor's precheck lease. Keep the full attempt time;
charge overlapping seconds to the original manager once.
"""
import fcntl
from protocol11 import *
import eval11 as ev

def retry(case,attempt,gpus):
    root=LOG/'eval'/case/'formal'/attempt
    parent=root/'execution.json'
    with (OUT/'runtime/precheck.lock').open('a+') as lk, (OUT/'runtime/eval.lock').open('a+') as lease:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(OUT/'runtime/eval.lock')['case']==case
        pl=verified()
        meta=ev.prerequisites(case,pl)
        job=read(parent)
        assert job['active'] and job['status']=='STARTED' and job['signature']==meta
        assert job['infrastructure_failure'] and {PHYSICAL[g] for g in gpus}<=set(eligible())
        evidence={}
        for g in gpus:
            code=job['exit_codes'][str(g)]
            err=root/f'gpu{g}.log'
            assert code not in (0,None) and ev.infrastructure(code,err.read_text()[-10000:])
            assert not Path('/proc',str(job['processes'][str(g)]['pid'])).exists()
            evidence[g]=dict(worker=g,gpu=PHYSICAL[g],exit=code,source=str(err),sha256=digest(err))
        ids=[w['wave'] for w in pl['protocol']['waves'] if w['worker'] in gpus]
        before={str(w):digest(wave_path(case,'formal',w)) for w in ids if wave_path(case,'formal',w).exists()}
        log(LOG/'recovery.jsonl',dict(case=case,utc=now(),parent=attempt,errors=evidence,prior=before,waves=ids))
        ev.assignments=lambda p,stage:[(w,'formal') for w in ids]
        ev.progress=lambda job,todo,prior,waiting:job.update(waves=sum(wave_path(case,s,w).is_file() for w,s in todo))
        def record(path,d):
            obj=dict(d)
            origin=read(parent)
            if 'end_ns' in origin:
                fcntl.flock(lease,fcntl.LOCK_EX)
                assert read(OUT/'runtime/eval.lock')['case']==case
                overlap=max(0.,(origin['end_ns']-int(d['attempt']))*1e-9)
            else:
                assert origin['manager']==job['manager']
                overlap=d['active_s']
            obj.update(parent=attempt,infra_evidence=evidence,prior=before,worker_active_s=d['active_s'],
                overlap_charged_to_parent_s=min(d['active_s'],overlap),active_s=max(0.,d['active_s']-overlap))
            save(path,obj)
        ev.save=record
        ev.launch(case,'formal',pl,meta,lk.fileno())
        for w,h in before.items():assert digest(wave_path(case,'formal',int(w)))==h
        log(LOG/'recovery.jsonl',dict(case=case,utc=now(),parent=attempt,prior_intact=True,ids=ids))
def monitor(case,attempt,workers):
    parent=LOG/'eval'/case/'formal'/attempt/'execution.json'
    job=read(parent)
    assert job['infrastructure_failure'] and all(job['exit_codes'][str(g)] not in (0,None) for g in workers)
    while True:
        job=read(parent)
        if 'end_ns' in job or not job['active'] or not Path('/proc',str(job['manager'])).exists():return
        allowed=set(eligible())
        ready={PHYSICAL[g] for g in workers}<=allowed
        log(LOG/'recovery_wait.jsonl',dict(utc=now(),case=case,attempt=attempt,workers=workers,admissible=ready))
        if ready:
            print(now(),'Recover',workers,flush=True)
            return retry(case,attempt,workers)
        time.sleep(90)
if __name__=='__main__':monitor(sys.argv[1],sys.argv[2],list(map(int,sys.argv[3:])))
