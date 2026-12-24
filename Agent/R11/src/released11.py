"""Overlap B42 on released workers only. Preserve A-before-B per worker and for publication."""
from protocol11 import *
from status11 import status
import fcntl
import eval11 as ev
from raw_review11 import inspect_plan,review_g3

def main():
    case='C3_B42';previous='C3_A42'
    assert not SEL.exists() and not (P/'decision_42.json').exists()
    live=read(LOG/'eval_live.json')
    assert live['case']==previous and live['stage']=='formal' and live['waiting_workers']==[0]
    pl=verified()
    meta=ev.prerequisites(case,pl)
    old=ev.prerequisites(previous,pl)
    assert meta==read(RESULTS/case/'spec.json')
    assert read(C/'raw_C3_C42.json')['status']=='PASS'
    logdir=OUT/'runtime'
    with (logdir/'precheck.lock').open('a+') as owned,(logdir/'eval.lock').open('a+') as lease:
        fcntl.flock(owned,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(logdir/'eval.lock')['case']==previous
        assert all(wave_path(case,z,w).exists() for w in pl['protocol']['repeat'] for z in ['repeatA','repeatB'])
        ev.gate(case,pl,meta,owned.fileno())
        p,review_spec,instructions=inspect_plan(case)
        assert review_spec==meta and len(review_g3(case,p,meta,instructions))==8
        sources=read(OUT/'review/interim_A42_integrity.json')
        assert sources['episodes']==1748 and sources['mismatches']==0
        pairs=[]
        for w in pl['protocol']['waves']:
            if w['worker']==0:continue
            f=wave_path(previous,'formal',w['wave'])
            assert digest(f)==sources['waves'][f.name]
            pairs.append((w['wave'],'formal'))
        assert len(pairs)==437
        assert read(LOG/'eval_live.json')['case']==previous
        assert not (RESULTS/previous/'run.json').exists()
        entry=dict(utc=now(),previous=previous,case=case,workers=[1,2,3,4,5,6,7],physical=list(PHYSICAL[1:]),evidence=digest(OUT/'review/interim_A42_integrity.json'),
                   G3=digest(C/f'G3_{case}.json'),pid=os.getpid(),command='source env.sh && "$EASY" src/released11.py',status='STARTED')
        log(LOG/'released.jsonl',entry)
        status('EVAL',previous,'physical GPU 0 awaiting capacity, B42 started only on completed A42 shards, see logs/released_live.json')
        ev.assignments=lambda plan,phase:pairs
        progress=ev.progress
        grabbed=False
        def track(job,planned,prior,waiting):
            nonlocal grabbed
            job['waves']=sum(wave_path(case,s,w).exists() for w,s in planned)
            if not grabbed and (RESULTS/previous/'run.json').exists():
                try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:
                    lease.seek(0);lease.truncate()
                    json.dump(dict(utc=now(),pid=os.getpid(),case=case),lease)
                    lease.flush();os.fsync(lease.fileno())
                    grabbed=True
            live=dict(utc=now(),case=case,workers=entry['workers'],completed_waves=job['waves'],episodes=4*job['waves'],waiting_workers=sorted(waiting),
                      waiting_gpus=sorted({PHYSICAL[x] for x in waiting}),elapsed=job['elapsed'],valid_steps=sum(ev.steps(wave_path(case,s,w)) for w,s in planned if wave_path(case,s,w).exists()))
            save(LOG/'released_live.json',live)
            if grabbed:progress(job,[(w,'formal') for w in range(500)],prior,waiting|{0:{}})
        ev.progress=track
        ev.launch(case,'formal',pl,meta,owned.fileno())
        log(LOG/'released.jsonl',dict(entry,utc=now(),status='SHARDS_COMPLETE'))
if __name__=='__main__':main()
