"""A live throughput estimate. Episode commits alone lag at long and highly contended tasks."""
from pathlib import Path
import os,json,time,statistics,re
from collections import defaultdict
from bench_records import native
R=Path(__file__).resolve().parent;D=R/'raw'
def live():
    now=time.time();budget=max(0,1797377700-now)
    costs=defaultdict(list);queues={};recent={};submitted=0;active=[]
    for f in (D/'bench').glob('*/plan.json'):
        root=f.parent
        if root.name.startswith('cal'):continue
        try:plan,db,work,rows,errors=native(root)
        except Exception:continue
        completed=set()
        for i,x in rows.items():
            completed.add(x['eid']);submitted+=1
            j=plan['queue'][i]
            if j['policy']!='JointFull':costs[j['suite']].append((x['steps']+7)//8)
        if len(rows)==len(plan['queue']):continue
        active.append((root,plan,rows,completed))
    for root,plan,rows,completed in active:
        tasks={};current={};batches={}
        for p in (root/'traces').glob('*.plans.jsonl'):
            with p.open() as src:
                for line in src:
                    if not line.endswith('\n'):continue
                    item=json.loads(line);name=item['name']
                    if item['eid'] not in completed:
                        tasks[name]=item['physical_step']+8;current[name]=item['end']
                    batches[item['start']]=(item['batch'],item['server_ms']/1000,item['end'])
        if not batches:continue
        keys=sorted(batches)[-6:];ms=[batches[k] for k in keys]
        current_t=max(0,time.monotonic()-max(v[-1] for v in ms)/1e9)
        time_per=max(current_t/max(1,ms[-1][0]),sum(v[1] for v in ms)/sum(v[0] for v in ms))
        per_suite={s:statistics.mean(a) for s,a in costs.items()}
        mean=statistics.mean(per_suite.values()) if len(per_suite)==4 else 25
        need=0
        for i,j in enumerate(plan['queue']):
            if i in rows:continue
            prior=per_suite.get(j['suite'],mean)
            sofar=tasks.get(j['name'],0)/8
            remaining=[n-sofar for n in costs.get(j['suite'],[]) if n>sofar]
            n=statistics.mean(remaining) if remaining else max(1,prior-sofar)
            need+=n
        queues[root.name]=dict(steps=tasks,seconds_since_last=round(current_t),s_per_request=round(time_per,2),
            remaining_req=round(need),eta_s=round(need*time_per),approx_triples_capacity=int(budget/(mean*time_per+6)/3),
            historical_mean_plans_by_suite={k:round(v,1) for k,v in per_suite.items()})
    avg=float(Path('/proc/pressure/cpu').read_text().split('avg60=')[1].split()[0])
    return dict(recent_forecast=queues,valid_commits=submitted,psi60=avg,resource_hold_secondary=(avg>=10 or os.getloadavg()[1]>=38))
if __name__=='__main__':print(json.dumps(live(),ensure_ascii=False))
