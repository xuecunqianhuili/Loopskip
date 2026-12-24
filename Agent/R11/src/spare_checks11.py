"""During a capacity wait, run only the pending first G3 pass of other 42 routes on released UUIDs."""
import eval11 as ev
from protocol11 import *
from devices import env_for
import fcntl
def precheck(case):
    assert case in ('C3_C42','C3_A42','C3_B42')
    pl=verified()
    meta=ev.prerequisites(case,pl)
    live=read(LOG/'eval_live.json')
    if live['case']!='C3_S42' or live['stage']!='repeatA' or not live['waiting_gpus']:return
    job=read(ev.attempts('C3_S42','repeatA')[-1])
    done={int(k) for k,v in job['exit_codes'].items() if v==0}
    assert job['signature']==spec('C3_S42',pl)
    # S42 rechecks free memory again before launching any subsequent phase.
    req=read(C/'capacity.json')['required_free_MiB']
    admitted={d['i'] for d in resources()['devices'] if d['free_MiB']>=req}
    selected={w for w in done if PHYSICAL[w] in admitted}
    with (OUT/'runtime/precheck.lock').open('a+') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        atomic(RESULTS/case/'spec.json',meta)
        a=ev.assignments(pl,'repeatA')
        selected_pairs=[(w,s) for w,s in a if pl['protocol']['waves'][w]['worker'] in selected]
        if not selected_pairs:return
        print(now(),case,selected_pairs,flush=True)
        ev.assignments=lambda p,stage:selected_pairs
        ev.progress=lambda job,todo,prior,waiting:job.update(waves=sum(wave_path(case,s,w).is_file() for w,s in todo))
        ev.launch(case,'repeatA',pl,meta,lk.fileno())
if __name__=='__main__':precheck(sys.argv[1])
