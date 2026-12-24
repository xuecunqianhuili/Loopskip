"""Second cold run for repeatB slots already covered on the first half of the UUID list."""
from protocol11 import *
import fcntl,eval11 as ev
def run(case):
    assert case in ['C3_C42','C3_A42','C3_B42']
    live=read(LOG/'eval_live.json')
    if live['case']!='C3_S42' or live['stage']!='repeatA' or not live['waiting_gpus']:return
    pl=verified()
    meta=ev.prerequisites(case,pl)
    assert meta==read(RESULTS/case/'spec.json')
    available=set(eligible())
    with (OUT/'runtime/precheck.lock').open('a+') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pairs=[(w,s) for w,s in ev.assignments(pl,'repeatB') if s=='repeatB' and wave_path(case,'repeatA',w).exists()
            and pl['protocol']['waves'][w]['gpu'] in available]
        if not pairs:return
        ev.assignments=lambda p,stage:pairs
        ev.progress=lambda job,todo,prior,waiting:job.update(waves=sum(wave_path(case,s,w).is_file() for w,s in todo))
        ev.launch(case,'repeatB',pl,meta,lk.fileno())
        for w,_ in pairs:
            a,b=[ev.committed(case,s,meta,pl,w) for s in ['repeatA','repeatB']]
            assert canonical(ev.fixed(a))==canonical(ev.fixed(b))
            print(now(),case,w,'bitwise PASS',flush=True)
if __name__=='__main__':run(sys.argv[1])
