"""Small, read-only snapshots of submitted episodes and still growing traces."""
from pathlib import Path
import time,json,statistics,collections,os
from bench_records import native
R=Path(__file__).resolve().parent
D=R/'raw'
def load(p):return json.loads(p.read_text())
def report():
    t=time.time();eta={}; ep=collections.defaultdict(dict); total_wall=0.;planned=set(); costs=collections.defaultdict(list)
    for r in sorted((D/'bench').glob('*/plan.json')):
        root=r.parent
        try:plan,db,items,rows,errors=native(root)
        except Exception as exc:
            eta[root.name]=str(exc);continue
        ts=list((root/'traces').glob('*.steps.jsonl'))
        nbytes=sum(p.stat().st_size for p in ts)
        last=max([p.stat().st_mtime for p in ts]+[plan['start']])
        end=load(root/'summary.json')['end'] if (root/'summary.json').exists() and (root/'summary.json').stat().st_mtime>last else t
        seconds=end-plan['start']
        remain=len(plan['jobs'])-len(rows)
        business=root.name.startswith(('main','ext','rescue','jointfull','pair'))
        if business:total_wall+=seconds
        eta[root.name]=dict(valid=len(rows),planned=len(plan['jobs']),missing=remain,errors=len(errors),success=sum(r['metrics']['success'] for r in rows.values()),
              wall_s=round(seconds),episodes_h=round(len(rows)*3600/max(seconds,1),2),eta_s=round(remain*seconds/len(rows)) if rows else None,
              idle_s=round(t-last) if remain else 0,trace_bytes=nbytes,attempts=len(list(root.glob('attempt-*'))))
        for i,job in enumerate(plan['queue']):
            key=(job['suite'],job['task'],job['init'])
            if business:planned.add(key)
            if i not in rows:continue
            if business:
                ep[key][job['policy']]=rows[i]['metrics']['success']
                costs[job['suite']].append(rows[i]['elapsed_sec'])
    trios=sum(all(p in x for p in ['A','G6','Joint']) for x in ep.values())
    pairs=sum(all(p in x for p in ['A','G6']) for x in ep.values())
    budget=max(0,1797377700-t)
    valid=sum(map(len,ep.values()))
    throughput=valid/max(total_wall,1)
    avg={s:round(statistics.mean(a),2) for s,a in costs.items()}
    balanced=round(sum(avg.values())/4/2,2) if len(avg)==4 else 0
    conservative=max(balanced,1/throughput) if throughput else 0
    offline={}
    for name,count in [('train',1280),('dev',640),('test',640)]:
        a=[p.stat().st_mtime for p in (D/name).glob('*.npz')]
        if len(a)<2:continue
        rate=4*(len(a)-1)/max(1,max(a)-min(a))
        offline[name]=dict(rate=round(rate,4),eta_s=round((count-4*len(a))/rate))
    stale={}
    if (D/'heartbeats.jsonl').exists():
        prev=[json.loads(l) for l in (D/'heartbeats.jsonl').read_text().splitlines() if l.strip()]
        for name,row in eta.items():
            if isinstance(row,dict) and row['missing'] and row['idle_s']>=1200:
                x=[r['bench'][name] for r in prev if name in r.get('bench',{}) and r['unix']<t-1080]
                if x and x[-1].get('trace_bytes')==row['trace_bytes']:
                    stale[name]='no physical step over 20 min; inspect process, native errors and shard logs before any resume'
    running={r['lane']:r for r in (load(q) for q in (D/'state').glob('*.json')) if r['status']=='running'}
    extra=int(budget/conservative/3) if conservative else None
    # Apply the per-service estimate to the independently bounded 24–25 portion.
    remaining2=max(0,72-sum(k[2] in [24,25] and all(p in row for p in ['A','G6','Joint']) for k,row in ep.items()))
    joint_total=extra+min(remaining2,extra) if extra is not None and 'secondary' in running else extra
    from forecast import live
    forecast=live()
    if forecast['resource_hold_secondary']:joint_total=extra
    return dict(**forecast,estimated_both_services_additional=joint_total,bench=eta,offline=offline,unique_A_G6=pairs,unique_triples=trios,planned_states=len(planned),paired_jobs_valid=valid,
                estimated_additional_triples=int(budget/conservative/3) if conservative else None,
                estimated_additional_pairs=int(budget/conservative/2) if conservative else None,elapsed_s_by_suite=avg,alerts=stale)
if __name__=='__main__':print(json.dumps(report()))
