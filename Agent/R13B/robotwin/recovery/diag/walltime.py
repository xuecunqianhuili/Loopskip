"""Account for service seconds in the retired Twin run. No scoring or extrapolation of success."""
from protocol import *
from datetime import datetime as dt
from collections import Counter
import statistics as st
legacy='e5c380b8b4af97990b77e6ac2dc936ec3baec8a6a43c405308700bd512387422'
src=TRAINING_ROOT/'logs/eval'/legacy/'services.jsonl'
rows=[r for r in map(json.loads,src.read_text().splitlines()) if r['kind']=='full']
folder=TRAINING_ROOT/'results'/legacy/'C'
require(len(rows)==16 and len(list(folder.glob('*.json')))==283,'old attempt changed')
committed=[]
spans=[]
hashes={}
gaps=[]
first=tail=no_commit=0.
tasks=Counter()
for r in rows:
    require(r['sid']==legacy,'wrong session')
    t1=dt.fromisoformat(r['finished']).timestamp()
    t0=t1-r['elapsed_s']
    spans.append((t0,t1))
    log=Path(r['log'])
    keys=[Path(l.split()[1]) for l in log.read_text().splitlines() if l.startswith('committed ')]
    require(all(f.parent==folder for f in keys),'wrong file path')
    recs=[L.load(q) for q in keys]
    for q,v in zip(keys,recs):
        require(v['kind']=='full' and v['sig']==legacy and v['trial']['task']==L.cells(B)[r['cell']][0] and q.name not in hashes,'bad record')
        hashes[q.name]=sha(q)
        tasks[v['trial']['task']]+=1
    if not recs:
        no_commit+=t1-t0
        continue
    committed.extend(recs)
    times=[dt.fromisoformat(v['finished']).timestamp() for v in recs]
    first+=times[0]-t0-recs[0]['episode_s']
    tail+=t1-times[-1]
    gaps.extend((t-p,v['episode_s']) for t,p,v in zip(times[1:],times,recs[1:]))
n=len(committed)
require(set(hashes)=={q.name for q in folder.glob('*.json')},'unmatched log and committed records')
wall=max(t1 for _,t1 in spans)-min(t0 for t0,_ in spans)
total=sum(r['elapsed_s'] for r in rows)
execution=sum(v['episode_s'] for v in committed)
planning=sum(v['planning_s'] for v in committed)
other_gap=sum(t-e for t,e in gaps)
parts={'planning':planning,'other_inside_episode':execution-planning,'between_completed_episodes':other_gap,
       'startup_to_first_rollout':first,'after_last_commit':tail,'services_without_commits':no_commit}
require(abs(total-sum(parts.values()))<0.1,'service seconds missing')
continuous=st.mean(t for t,e in gaps)
doc=dict(archive_only=True,source=str(src),source_sha256=sha(src),legacy=legacy,commits=n,
         tasks=dict(tasks),record_hash=L.digest(hashes),wall_s=wall,service_s=total,equivalent_lanes=total/wall,
         releases=dict(Counter(r['release'] or 'none' for r in rows)),per_episode_s={k:v/n for k,v in parts.items()},
         avg_service_s=total/n,rate=n*3600/wall,seconds_per_contiguous_interval=continuous,intervals=len(gaps),
         wall_hours_if_same_load=wall*10000/n/3600,
         examples_not_eta=[dict(constant_lanes=k,observed_cost_hours=total/n*1e4/3600/k,
                              continuous_gap_hours=continuous*1e4/3600/k)for k in (8,16)])
L.seal(D/'review'/legacy/'time_account.json',doc)
print(json.dumps(doc,indent=1))
libero=REPO/'Agent/R10F/results/F5_42'
old=read(libero/'run.json')
cases=libero/'episodes.jsonl'
require(old['episodes_sha256']==sha(cases) and old['episodes']==2000 and old['waves']==500,'LIBERO evidence')
with cases.open() as f: durations=[json.loads(line)['episode_s'] for line in f]
require(len(durations)==old['episodes'],'LIBERO count')
comparison=dict(libero_run=sha(libero/'run.json'),libero_records=old['episodes_sha256'],archived_twin_time=L.digest(doc),
    libero_n=len(durations),libero_effective=sum(durations)/old['full_elapsed_s'],libero_wall_s=old['full_elapsed_s'],
    libero_avg_control=st.mean(durations),twin_effective=execution/wall,twin_avg_control=execution/n,
    twin_vs_libero_cases_per_hour=(n/wall)/(len(durations)/old['full_elapsed_s']))
L.seal(D/'review'/legacy/'libero_time.json',comparison)
print(json.dumps(comparison,indent=1))
