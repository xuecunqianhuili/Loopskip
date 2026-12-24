"""Run only fixed, non-scoring G3 waves of later cases on the same released devices."""
import fcntl
from protocol11 import *
import eval11 as ev

def main(current,target,phase):
    assert phase in ('repeatA','repeatB')
    model,tag=current.split('_')
    seed=tag[-2:]
    order='SCAB' if seed=='42' else 'BACS'
    assert target in [model+'_'+r+seed for r in order[order.index(tag[0])+1:]]
    manifest=verified()
    meta=ev.prerequisites(target,manifest)
    with (OUT/'runtime/precheck.lock').open('a+') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        live=read(LOG/'eval_live.json')
        if live['case']!=current or not live['waiting_gpus']:return
        if live['stage']=='formal' and live['completed_waves']>450:return
        task=read(ev.attempts(current,live['stage'])[-1])
        if task.get('active') or task.get('infrastructure_failure'):return
        if live['stage']=='formal':assert task['signature']==spec(current,manifest)
        available=set(eligible())-set(live['waiting_gpus'])
        first=ev.assignments(manifest,'repeatA')
        prior={wave_path(target,s,w):digest(wave_path(target,s,w)) for w,s in first if wave_path(target,s,w).exists()}
        pairs=[]
        for w,s in ev.assignments(manifest,phase):
            if manifest['protocol']['waves'][w]['gpu'] not in available or wave_path(target,s,w).exists():continue
            if phase=='repeatB':
                if s=='repeatA' and len(prior)!=8:continue
                if not wave_path(target,'repeatA' if s=='repeatB' else 'repeatB',w).exists():continue
            pairs.append((w,s))
        if not pairs:return
        atomic(RESULTS/target/'spec.json',meta)
        print(now(),target,phase,pairs,flush=True)
        ev.assignments=lambda p,stage:pairs
        def progress(job,todo,prior,waiting):
            job.update(waves=sum(wave_path(target,s,w).is_file() for w,s in todo))
            if waiting and not job['active'] and job['elapsed']>75:raise SystemExit(75)
        ev.progress=progress
        ev.launch(target,phase,manifest,meta,lease.fileno())
        assert all(digest(p)==sha for p,sha in prior.items())
        if phase=='repeatB':
            for w,_ in pairs:
                a,b=[ev.committed(target,s,meta,manifest,w) for s in ['repeatA','repeatB']]
                assert canonical(ev.fixed(a))==canonical(ev.fixed(b))
            print(now(),target,'repeatB PASS',len(pairs)*4,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
