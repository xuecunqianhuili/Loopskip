"""CPU-only inspection of original per-batch dispatches or a committed R10F group."""
import argparse
from common import OUT,read,save,digest
import verifyf as v


def inspect_prior():
    static,schedule,ev=v.check_static(OUT)
    archive={}
    for case in v.HISTORY:
        ref=case[0]+'_'+case[-2:]
        path=v.R09/'recordings'/ref
        cache=dict(executable=read(OUT/'plans/waves.json')['protocol']['version']['executable'])
        batches=0
        journal={}
        for i in range(500):
            commit=read(path/f'wave_{i:03d}.json')
            rows=commit['rows']
            log=v.R09/v.check_worker(OUT,case,'formal',commit['execution'],i,cache,True)
            v.check_dispatch(log,rows,commit['execution']['worker_pid'],True,cache)
            batches+=max(r['requests'] for r in rows)
            for row in rows:
                v.check_timing(row,True)
                v.check_fields(row,**schedule[v.ident(row)],**static)
        journal={str(p):digest(p) for p in cache if p!='executable'}
        archive[case]=dict(batches=batches,journal=journal)
        print(case,'verified worker processes and dispatches',batches,flush=True)
    save(OUT/'checks/stats_history_dispatch.json',dict(status='PASS',archive=archive,verification=digest(v.__file__)))


def current(case):
    static,schedule,ev=v.check_static(OUT)
    model,seed=case.split('_')
    result=OUT/'results'/case
    spec=dict(**static,model_sha256=digest(ev['models'][model]),noise_sha256=v.NOISE[int(seed)])
    rows,motion,latency=v.check_case(OUT,case,{},schedule,spec,None,True)
    save(OUT/f'checks/stats_case_{case}.json',dict(status='PASS',case=case,episodes=len(rows),long=len(motion),
         latency=latency,episodes_sha256=digest(result/'episodes.jsonl'),run_sha256=digest(result/'run.json'),
         verification=digest(v.__file__)))
    print(case,'PASS',len(rows),len(motion),latency['batches'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['archive',*v.CASES])
    mode=p.parse_args().mode
    inspect_prior() if mode=='archive' else current(mode)
