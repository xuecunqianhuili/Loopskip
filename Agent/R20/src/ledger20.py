"""Independent replay-aware accounting. Only read formal receipts following seal and pairing."""
from common20 import *
from collections import defaultdict
import csv,io
def resource_rows(write):
    check(read('checks/pairs.json')['status']=='PASS' and read('checks/seal.json')['weight']==sha('weights/router.pt'),'formal incomplete')
    proof=signed('checks/sim_pack.json')
    durations=defaultdict(list)
    def coverage(intervals):
        by=defaultdict(list)
        for a,b,i in intervals:by[i].append((a,b))
        total=0.
        for events in by.values():
            last=0.
            for a,b in sorted(events):
                total+=max(0,b-max(last,a));last=max(last,b)
        return total
    ledger=io.StringIO()
    totals={}
    w=csv.writer(ledger,lineterminator='\n')
    w.writerow(['receipt','sha256','group','device','queries','prefix_replayed','setup_s','episode_s','planning_s','finished_s'])
    for group,n in [('mother',1536),('null',proof['counts']['null']),('u',4608),('123',proof['counts'].get('123',0)),('formal',1200)]:
        rows=sorted((D/'collection'/group).glob('*.json'))
        check(len(rows)==n,group)
        for f in rows:
            a=signed(f)
            q=sum(p['t5_calls'] for p in a['plans'] if not p['replay'])
            check(q==a['queries']==a['graph_replays']==60-sum(p['replay'] for p in a['plans']),f)
            check(all(not p['replay'] or p['seconds']==0 for p in a['plans']),'prefix wall time')
            label=group if group!='u' else 'u-'+a['split']
            v=totals.setdefault(label,dict(runs=0,queries=0,prefix_replayed=0))
            t=a['finished_s'];gpu=a['hardware']['id'];u=a['setup_s'];b=a['episode_s']
            durations[label].append((t-b-u,t,gpu))
            v['runs']+=1;v['queries']+=q;v['prefix_replayed']+=60-q
            w.writerow([str(f.relative_to(D)),sha(f),label,gpu,q,60-q,u,b,a['planning_s'],t])
    for k,v in totals.items():
        runs=durations[k]
        v.update(wall_s=max(z[1] for z in runs)-min(z[0] for z in runs),active_card_s=coverage(runs))
    check(totals['formal']['queries']==72000 and totals['mother']['queries']==92160,'continuous planning')
    f='results/simulation_cost.csv'
    if write:put(f,ledger.getvalue(),True)
    check(Path(f).read_bytes()==ledger.getvalue().encode(),'cost table')
    doc=dict(status='PASS',table=sha(f),totals=totals)
    if write:put('results/simulation_cost.json',doc,True)
    check(doc==read('results/simulation_cost.json'),'cost ledger')
    return doc
if __name__=='__main__':print(resource_rows('publish' in sys.argv))
