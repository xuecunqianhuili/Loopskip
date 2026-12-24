"""Within a C3 42 capacity wait, complete eligible first-pass and restarted G3 samples in separate managers."""
from protocol11 import *
import fcntl,eval11 as ev

def remaining(case,phase):
    assert case in ('C3_A42','C3_B42') and phase in ('repeatA','repeatB')
    pl=verified()
    meta=ev.prerequisites(case,pl)
    live=read(LOG/'eval_live.json')
    if not live['waiting_gpus']:return
    if (live['case'],live['stage']) not in (('C3_C42','repeatB'),('C3_A42','formal')):return
    if live['case']=='C3_A42':assert case=='C3_B42' and live['completed_waves']<450
    job=read(ev.attempts(live['case'],live['stage'])[-1])
    done=set(PHYSICAL)-set(live['waiting_gpus'])
    if job['active']:
        done-={PHYSICAL[int(w)] for w,rc in job['exit_codes'].items() if rc is None}
    available=set(eligible()) & done
    with (OUT/'runtime/precheck.lock').open('a+') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(RESULTS/case/'spec.json')==meta
        before={}
        if phase=='repeatB':
            for w,s in ev.assignments(pl,'repeatA'):
                p=wave_path(case,s,w)
                if not p.is_file():return
                ev.committed(case,s,meta,pl,w)
                before[p]=digest(p)
        pairs=[(w,s) for w,s in ev.assignments(pl,phase) if pl['protocol']['waves'][w]['gpu'] in available and not wave_path(case,s,w).exists()]
        if not pairs:return
        print(now(),case,phase,pairs,flush=True)
        ev.assignments=lambda p,stage:pairs
        def progress(job,todo,prior,waiting):
            job.update(waves=sum(wave_path(case,s,w).is_file() for w,s in todo))
            if waiting and not job['active'] and job['elapsed']>75:raise SystemExit(75)
        ev.progress=progress
        ev.launch(case,phase,pl,meta,lk.fileno())
        if phase=='repeatB':
            assert all(digest(p)==sha for p,sha in before.items())
            for w,_ in pairs:
                a,b=[ev.committed(case,s,meta,pl,w) for s in ['repeatA','repeatB']]
                assert canonical(ev.fixed(a))==canonical(ev.fixed(b))
                print(now(),case,w,'bitwise PASS',flush=True)
if __name__=='__main__':remaining(*sys.argv[1:])
