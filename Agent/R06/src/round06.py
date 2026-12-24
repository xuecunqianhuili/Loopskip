"""One immutable closed-loop experiment using eight whole-task workers."""
from common import *
import os,time,subprocess,sys
from devices import env_for,now,snapshot
from evaluate import db_path,rows,finish,result_path
from collections import Counter

def run(case):
    assert os.getenv("TMUX")
    if case=='Step0':
        assert read(C/'step0_parity.json')['status'] in ('NUMERIC_PASS','PASS')
    else:
        assert read(C/'step0_parity.json')['status']=='PASS'
        assert read(C/f'{CASES[case][0]}_export.json')['merge_pass']
    assert len(snapshot()['eligible'])==8
    cmd=[os.environ['EASY'],'src/evaluate.py',case]
    subprocess.run(cmd+['--plan'],check=True)
    plan=read(OUT/f'plans/{case}.json')
    jobs=plan['jobs']; size=sum(j['count'] for j in jobs)
    assert size==(50 if case=='Step0' else 2000)
    path=LOG/f'eval_{case}_times.json'
    start=read(path)['started'] if path.exists() else time.time()
    if not path.exists(): save(path,dict(started=start))
    started=time.time()
    for attempt in range(2):
        if all(result_path(case,j).exists() for j in jobs): break
        processes=[]
        for i in range(8):
            with (LOG/f'eval_{case}_{i}.log').open('a') as f:
                print('start',case,now(),i,attempt,file=f,flush=True)
                processes.append(subprocess.Popen(cmd,env=env_for([i]),stdout=f,stderr=f))
        while any(p.poll() is None for p in processes):
            time.sleep(12)
            status=[p.poll() for p in processes]
            n=sum(len(rows(db_path(case,j))[0]) for j in jobs)
            print(now(),case,n,size,'elapsed',round(time.time()-start),'workers',status,flush=True)
        if all(p.returncode==0 for p in processes): break
        if not n: raise RuntimeError(f'{case}: workers failed before first episode')
    elapsed=time.time()-start
    totals=Counter(); failed=0
    for j in jobs:
        finish(case,j,plan['id'])
        r=read(result_path(case,j))
        totals[j['suite']]+=r['successes']
        failed+=r['errors']
    if not read(path).get('ended'):
        save(path,dict(started=start,ended=start+elapsed,total=size,counts=dict(totals),errors=failed))
    print(case,totals,sum(totals.values()),'wall',elapsed,'errors',failed)
    assert failed==0
    return sum(totals.values())

if __name__=='__main__': run(sys.argv[1])
