"""While a formal 42 shard waits for resources, submit only unscored first-pass G3 waves on released UUIDs."""
import fcntl
from protocol11 import *
import eval11 as ev
def main(case,phase='repeatA'):
    assert phase in ('repeatA','repeatB')
    assert case in ('C3_A42','C3_B42')
    pl=verified()
    meta=ev.prerequisites(case,pl)
    with (OUT/'runtime/idlechecks.lock').open('a+') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        live=read(LOG/'eval_live.json')
        if live['case']!='C3_C42' or live['stage']!='formal' or live['completed_waves']>420:return
        origin=read(ev.attempts('C3_C42','formal')[0])
        assert origin['signature']==spec('C3_C42',pl) and origin['infrastructure_failure']
        done={int(k) for k,v in origin['exit_codes'].items() if v==0}
        admitted=set(eligible())-{3}
        selected={w for w in done if PHYSICAL[w] in admitted}
        a=ev.assignments(pl,phase)
        if phase=='repeatB':
            a=[(w,s) for w,s in a if s=='repeatB' and wave_path(case,'repeatA',w).is_file()]
        pairs=[(w,s) for w,s in a if pl['protocol']['waves'][w]['worker'] in selected and not wave_path(case,s,w).exists()]
        if not pairs:return
        atomic(RESULTS/case/'spec.json',meta)
        print(now(),case,pairs,flush=True)
        ev.assignments=lambda p,stage:pairs
        def progress(job,todo,prior,waiting):
            job.update(waves=sum(wave_path(case,s,w).is_file() for w,s in todo))
            if waiting and not job['active'] and job['elapsed']>75:raise SystemExit(75)
        ev.progress=progress
        ev.launch(case,phase,pl,meta,lk.fileno())
        if phase=='repeatB':
            for w,s in pairs:
                a,b=[ev.committed(case,st,meta,pl,w) for st in ('repeatA','repeatB')]
                assert canonical(ev.fixed(a))==canonical(ev.fixed(b))
                print(now(),case,w,'PASS',flush=True)
if __name__=='__main__':main(*sys.argv[1:])
