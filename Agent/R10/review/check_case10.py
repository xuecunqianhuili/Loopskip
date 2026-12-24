"""Early read-only check of a completed group. Final publication still replays all four together."""
import argparse
import os
import time
import stats10
import verify10
from common import OUT, read, digest, save, canonical

def main(cases):
    assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    plan=read(OUT/'plans/waves.json')
    static={k:plan[k] for k in ('protocol_sha256','topology_sha256')}
    schedule=verify10.check_plan(plan)
    common={}
    anchors={}
    for case in cases:
        start=time.monotonic()
        model,seed=case.split('_')
        source=digest(OUT/f'results/{case}/episodes.jsonl')
        record=read(OUT/f'checks/{"G1" if model=="C3" else "merge_C6"}.json')
        assert record['status']=='PASS'
        weight=record['sha256']
        assert digest(record['weights'])==weight
        sig=dict(**static,model_sha256=weight,noise_sha256=verify10.NOISE[int(seed)])
        rows,diag,lat=verify10.check_case(OUT,case,common,schedule,sig,None,True)
        got,observed=stats10.collect(OUT,case,int(seed),model,plan,anchors,[])
        assert rows==got and all(anchors[k][:2]==v for k,v in common.items())
        assert lat['wall_s']==observed['wall_s'] and lat['requests']==observed['requests']
        assert digest(OUT/f'results/{case}/episodes.jsonl')==source
        summary=dict(status='PASS',case=case,scope='Single complete group only. Final release replays all four.',
            source_sha256=digest(__file__),stats_sha256=digest(stats10.__file__),verifier_sha256=digest(verify10.__file__),
            episodes_sha256=source,elapsed_s=time.monotonic()-start,episodes=len(rows),keys_sha256=canonical(sorted(rows.items())),
            reused=lat['reused'],waves=500,repeat_episodes=64,successes=sum(v[0] for v in rows.values()),**sig)
        save(OUT/f'checks/stats_preflight_{case}.json',summary)
        print(case,'independent verified',len(rows),summary['elapsed_s'])

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('cases',nargs='+',choices=verify10.CASES)
    main(cli.parse_args().cases)
