from common20 import *
import math
def records(p):
    if not Path(p).exists():return []
    data=[]
    for line in Path(p).read_text().splitlines():
        try:data.append(json.loads(line))
        except ValueError:pass
    return data
def counts(s):
    sim=s.get('sim',{})
    return dict(candidates=s.get('candidates',0),updates=sum(s.get('updates',{}).values()),**{k:sim.get(k,0) for k in ['roots','mother','null','u','123','reuse123','formal']})
def inspect(s,force=False):
    t=s['ts']
    old=get('state/inspection.json')
    if not force and t-old.get('ts',0)<1200:return
    history=records('logs/samples.jsonl')
    start=min(history,key=lambda x:abs(x['ts']-t+1200)) if history else s
    current,prior=counts(s),counts(start)
    delta={k:v-prior[k] for k,v in current.items()}
    sec=max(1.,t-start['ts'])
    missing=get('checks/propose.json').get('missing')
    rates={k:delta[k]/sec for k in delta}
    targets=dict(candidates=223560+(missing or 0),roots=1536,mother=1536,u=4608,formal=1200)
    eta={k:round((total-current[k])/rates[k]) if rates[k]>0 else (0 if current[k]>=total else None) for k,total in targets.items()}
    # Throughput forecasts never depend on sim outcome, score, observed command or specific task.
    phase_now=sum(current[k] for k in ('mother','null','u','123','formal'))
    phase_then=sum(prior[k] for k in ('mother','null','u','123','formal'))
    rate=(phase_now-phase_then)/sec
    outstanding=dict(mother=1536-current['mother'],null=31-current['null'],u=4608-current['u'],
                      dev123=1152-current['123']-current['reuse123'],formal=1200-current['formal'])
    est={k:round(v/rate) if rate>0 else (0 if v==0 else None) for k,v in outstanding.items()}
    fill_left=(missing-current.get('candidates',0)+223560) if missing is not None else None
    fill_recent=[a for a in records('logs/labels.jsonl') if '/fill/' in a['file'] and a['end']>start['ts'] and a['end']<=t]
    fr=sum(a['n'] for a in fill_recent)/max(1,t-max(start['ts'],min((a['start'] for a in fill_recent),default=t)))
    if fill_left is not None and not fill_left:eta['fill']=0
    elif fill_left is not None and fr:eta['fill']=round(fill_left/fr)
    if 'fill' in eta:eta['candidates']=eta['fill']
    eta['dev123']=round(outstanding['dev123']/(rates['123']+rates['reuse123'])) if rates['123']+rates['reuse123']>0 else (0 if outstanding['dev123']==0 else None)
    events=records('logs/events.jsonl')
    chunks=records('logs/labels.jsonl')
    recent=[x for x in chunks if x['end']>start['ts']]
    C=[sum(x[k] for x in recent) for k in ('n','text_s')]
    errors=[k for k in events if k['event']=='exit' and k.get('rc') and k['end']>=start['ts']]
    issues=[e for e in records('logs/lanes.jsonl') if e['stop']>=start['ts'] and not e['ok']]
    sim=s.get('sim',{})
    lanes=sim.get('lanes',0)
    bottleneck=('worker_error' if errors or issues else 'waiting_isolated_gpu' if current['formal']==1200 else
        'cpu' if sim.get('cpu_idle_pct',100)<3 else 'text_or_policy' if C[0] and C[1]>.04*C[0] else
        'simulator' if lanes else 'reset_or_offline')
    last={k:next((c['file'] for c in reversed(chunks) if '/'+k+'/' in c['file']),None) for k in ['train','dev','fill']}
    for k in ['mother','null','u','123','formal']:
        f=max(Path('collection',k).glob('*.json'),key=lambda x:x.stat().st_mtime,default=None)
        last[k]=str(f) if f else None
    record=dict(ts=t,time=s['time'],elapsed_s=sec,totals=current,delta=delta,per_s=rates,remaining_s=eta,fill_target=missing,
        capacity_remaining_s=est,sim_per_h=round(rate*3600,2),capacity_note='Sequential stage equivalents using aggregate 20 minute sim rate, dev123 before any further reuse, excluding audit and possible idle time',
        jobs={k:dict(pid=j['pid'],idx=j['idx'],peak=j.get('peak')) for k,j in s['jobs'].items()},
        cpu_idle_pct=sim.get('cpu_idle_pct'),headroom=s['headroom_mib'],lanes=lanes,latest=last,steps=s.get('updates'),
        bottleneck=bottleneck,failures=errors,issues=issues[-8:],mean_t5_ms=1000*C[1]/C[0] if C[0] else None,
        stalled=not any(delta.values()) and sec>1100 and current['formal']<1200)
    log('logs/inspection20.jsonl',record);put('state/inspection.json',record)
    return record
if __name__=='__main__':print(json.dumps(inspect(read('STATUS.json'),True),indent=1))
