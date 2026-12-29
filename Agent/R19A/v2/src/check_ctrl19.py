"""Offline recovery and publication tests. No simulator, model, device or production result writes."""
from base19 import *
import final19 as result, rollup, tick
from unittest.mock import patch
from stats19 import timing
from test_stats19 import fixtures, timed
def check_completion(d,sandbox):
    with patch.object(rollup,'A',sandbox),patch.object(result,'A',sandbox):
        pack=fixtures(d)
        out=sandbox/'results'/d;folder=sandbox/'latency'/d
        write(sandbox/d/'protocol.json',dict(fixture=True))
        for c,rows in pack.items():
            p=out/c/'episodes.jsonl'
            write(p,''.join(canon(row)+'\n' for row in rows))
            a=dict(status='ACCEPTED',weight=model(d),method='E-'+c,N=2,protocol_sha256=sha(sandbox/d/'protocol.json'),
                   episodes_path=str(p),episodes_sha256=sha(p),valid=TOTAL[d],successes=sum(r['success'] for r in rows))
            write(rollup.accepted(d,c),dict(a,signature_sha256=sig(a)))
        result.finish(d)
        check(not (out/'acceptance.json').exists(),'incomplete timing accepted')
        chunk=2 if d=='robotwin' else 10
        inputs=[dict(index=i,input_id=str(i),task=r['task'],mode=r['mode']) for i,r in enumerate(pack['F60'][::chunk])]
        write(folder/'inputs.json',inputs)
        timing(d,timed(len(inputs)),folder)
        a=dict(n=len(inputs),status='ACCEPTED',files={p.name:sha(p) for p in folder.iterdir()})
        write(folder/'acceptance.json',dict(a,signature_sha256=sig(a)))
        result.finish(d);receipt=sha(out/'acceptance.json')
        result.finish(d)
        check(receipt==sha(out/'acceptance.json'),'restarted receipt changed')
        write(folder/'timing.md','bad mock digest')
        try:result.finish(d)
        except ValueError:pass
        else:raise RuntimeError('damaged B1 archive accepted')
def check_gr():
    partial={c:[] for c in CASES};existing=set()
    with patch.object(tick,'rows',lambda d,c:partial[c]):
        jobs=0
        while (job:=next(tick.next_gr(),None)):
            c=job['case'];cell=job['cell']
            for i in range(job['start'],job['stop']):
                name=f'{cell:03}-{i:03}'
                check((c,name) not in existing,'duplicate GR1')
                existing.add((c,name))
                partial[c].append(Path(name+'.json'))
                if i==job['start'] and job['start']+1<job['stop'] and jobs%37==0:
                    # A restart part way through a shard may reorder ready shards but may never lose a key.
                    break
            jobs+=1
    check(len(existing)==4536 and len(partial['F60'])==936,'GR1 total')
    return jobs
if __name__=='__main__':
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU')
    with tempfile.TemporaryDirectory(dir=A/'tmp',prefix='controller-qa-') as directory:
        for d in TOTAL:check_completion(d,Path(directory))
    print(canon(dict(gpu=False,score_rows=0,domains=list(TOTAL),mock_publication=True,b1_corruption_rejected=True,
                     gr1_restart_shards=check_gr(),status='PASS',time=now())))
