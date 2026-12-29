"""Offline timing sensitivity only. No policy, scene generation or trial admission."""
from protocol import *
import heapq,collections
from datetime import datetime as dt

old='e5c380b8b4af97990b77e6ac2dc936ec3baec8a6a43c405308700bd512387422'
src=TRAINING_ROOT/'logs/eval'/old/'services.jsonl'
review=D/'review'/old
ref=L.load(review/'time_account.json')
require(ref['source_sha256']==sha(src),'service ledger changed')
times=collections.defaultdict(list)
log_hashes={}
totals=[]
all_hashes={}
peak={'policy':0,'sim':0,'both':0}
for row in map(json.loads,src.read_text().splitlines()):
    if row['kind']!='full':continue
    log=Path(row['log'])
    gpu=log.with_suffix('.gpu.jsonl')
    log_hashes[log.name]=sha(log)
    log_hashes[gpu.name]=sha(gpu)
    for line in gpu.read_text().splitlines():
        obs=json.loads(line)
        if not obs['process_mib']:continue
        proc=obs['process_mib'].copy()
        policy=proc.pop(str(obs['pid']),0)
        sim=sum(proc.values())
        for k,v in zip(('policy','sim','both'),(policy,sim,policy+sim)):
            peak[k]=max(peak[k],v)
    seq=[]
    for line in log.read_text().splitlines():
        if not line.startswith('committed '):continue
        f=Path(line.split()[1])
        x=L.load(f)
        require(x['sig']==old and x['kind']=='full' and f.name not in all_hashes,'record')
        all_hashes[f.name]=sha(f)
        seq.append(x)
    for a,b in zip(seq,seq[1:]):
        duration=(dt.fromisoformat(b['finished'])-dt.fromisoformat(a['finished'])).total_seconds()
        gap=duration-b['episode_s']
        residual=b['episode_s']-b['planning_s']
        require(gap>=0 and residual>=0 and len(b['plan_seconds'])==b['queries']==len(b['plans']) and
                sum(b['plan_seconds'])==b['planning_s'] and sum(x['executed'] for x in b['plans'])==b['steps'],'accounting')
        times[row['cell']].append((b['trial']['trial'],gap,residual,b['plan_seconds'],[x['executed'] for x in b['plans']]))
        totals.append(duration)
require(ref['record_hash']==L.digest(all_hashes) and len(totals)==ref['intervals']==275,'wrong population')
for v in times.values():v.sort()
def simulate(lanes,shared,scale,how):
    # Whole cell in original order, FIFO B1. No overlapping calls to the shared model.
    bank=iter(sorted(times))
    def generate():
        for c in bank:
            for _,gap,sim,plans,steps in times[c]:
                yield 'other',gap*scale
                for j,(p,k) in enumerate(zip(plans,steps)):
                    yield 'policy',p
                    if how=='per_control':weight=k/sum(steps)
                    elif how=='uniform':weight=1/len(plans)
                    else:weight=int(j==len(plans)-1)
                    yield 'other',sim*weight*scale
    streams=[generate() for _ in range(lanes)]
    free=[0.]*(1 if shared else lanes)
    events=[(0.,i) for i in range(lanes)]
    waited=[]
    end=0.
    while events:
        t,i=heapq.heappop(events)
        event=next(streams[i],None)
        if event is None:
            end=max(t,end)
            continue
        stage,cost=event
        if stage=='policy':
            j=0 if shared else i
            at=max(t,free[j])
            waited.append(at-t)
            t=free[j]=at+cost
        else:t+=cost
        heapq.heappush(events,(t,i))
    require(len(waited)==sum(len(x[3]) for v in times.values() for x in v),'dropped request')
    return dict(s=end,requests=len(waited),mean_wait_ms=sum(waited)*1000/len(waited),
        p95_wait_ms=sorted(waited)[int(.95*len(waited))]*1000,ratio_vs_one=sum(totals)/end)
base=simulate(1,True,1.,'per_control')
require(abs(base['s']-sum(totals))<.001,'non-identity schedule')
dedicated=simulate(2,False,1.,'per_control')
runs=[dict(nonmodel_factor=v,shape=shape,**simulate(2,True,v,shape))
      for v in (1.,1.25,1.5,2.) for shape in ('per_control','uniform','burst')]
require(all(q['s']+1e-4>=dedicated['s'] for q in runs),'invalid queue')
answer=dict(status='CPU_MODEL_ONLY',scope='Retired timing intervals only. No measured new speed or score.',
    assumptions='5 task-condition streams in fixed cell order. No startup or interruptions. Requests stay B1 FIFO. Durations held fixed except nonmodel_factor. Substep times imputed from executed controls or uniform or grouped. No GPU or I/O contention model.',
    legacy=old,log_digest=L.digest(log_hashes),account=sha(review/'time_account.json'),source=sha(Path(__file__)),
    intervals=len(totals),by_cell={str(c):len(v)for c,v in times.items()},one=base,independent_pair=dedicated,shared_pair=runs,
    observed_peak_mib=peak,projected_mib_before_additional_margin=dict(single_policy=8192,per_simulator=10752,pair_with_one_policy=29696))
L.seal(review/'queue_sensitivity.json',answer)
print('measured peaks',peak,'modelled lanes',base,dedicated)
for r in runs[::3]:print(r)
