"""Derive the timing and process inventory from the signed ledger and the recorded live PIDs."""
from common24 import *
from datetime import datetime,timezone,timedelta
import csv,io
from collections import Counter
def local(ts):
    return datetime.fromtimestamp(ts,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def records(p):
    with open(p) as f:
        for l in f:yield json.loads(l)
def calculate():
    a=read('checks/audit.json')
    check(a['status']=='PASS' and a['signature']==ident() and a['new_episodes']==3600,'terminal coverage')
    c=read('checks/dispatch_closed.json')
    check(c['signature']==ident() and c['active']==0 and not c['jobs'] and len(c['cards'])==8 and
        all(not d['pending_ours'] for d in c['cards'].values()),'still in use')
    start=read('state/formal.json')['started']; end=a['last_finish']
    check(start<=a['first_start']<=end<=c['ts'],'timing')
    hours=(end-start)/3600
    events=[v for v in records('logs/inspections.jsonl') if v['status'].get('formal_start')]
    samples=[r['status'] for r in records('logs/samples.jsonl')]
    peak=max([x['status'] for x in events]+samples,key=lambda r:r['live_environments'])
    check(len(set(peak['sim_pids']))==peak['live_environments'] and all(len(set(item['sim_pids']))==item['live_environments'] for item in samples),'live PIDs')
    p=Path('results/paired.csv')
    paired=list(csv.DictReader(p.open()))
    active={(k,row['id']):row[k+'_attempt'] for row in paired for k in 'SFD'}
    all_jobs={j['attempt']:j for j in records('logs/dispatch.jsonl') if j['split']=='official'}
    for (route,key),attempt in active.items():
        j=all_jobs[attempt];cell,idx=map(int,key.split('-'))
        check(j['route']==route and j['cell']==cell and idx in j['indices'] and j['shard']==cell%16,(route,key))
    check(len(active)==3600 and len(all_jobs)>=a['attempts'],'dispatch coverage')
    counts=Counter()
    paths=Counter()
    stream=io.StringIO(newline='')
    out=csv.writer(stream,lineterminator='\n')
    out.writerow(['attempt','route','cell','shard','first_trial','last_trial','renderer','model_token','model_pid','sim_pid','start_bjt','committed'])
    use=Counter(active.values())
    for k,j in all_jobs.items():
        child=get('state/child/'+k+'.json')
        out.writerow([k,j['route'],j['cell'],j['shard'],min(j['indices']),max(j['indices']),j['renderer'],j['token'],j['pid'],child.get('pid'),local(j['started']),use[k]])
        paths[j['route']]+=use[k]
        counts[j['renderer']]+=use[k]
    check(2 not in counts and paths==Counter(S=1200,F=1200,D=1200),'renderer and totals')
    commits=[v for v in records('logs/commits.jsonl') if v['route'] in 'SFD']
    ev=Counter((v['route'],v['id']) for v in commits)
    check(all(k in active and n==1 for k,n in ev.items()),'duplicate commit event')
    missing=set(active)-set(ev)
    for k,key in missing:
        check(signed('results/rows/'+k+'/'+key+'.json')['id']==key,'missing receipt')
    times=[x['status'] for x in events if '20min' in x['event']]
    return stream.getvalue(),dict(status='PASS',signature=ident(),code=sha(__file__),started=local(start),last_finish=local(end),hours=hours,wall_seconds=end-start,
        closed=local(c['ts']),episodes_hour=3600/hours,peak_envs=peak['live_environments'],peak_models=max(x['models'] for x in samples),
        peak_text=max(x['text'] for x in samples),peak_ts=peak['updated_bjt'],renderer_episodes={str(k):v for k,v in counts.items()},dispatches=len(all_jobs),
        effective_batches=len(use),commit_events=len(commits),missing_events=sorted([list(k) for k in missing]),issues=len(list(Path('state/issues').glob('*.json'))),
        recovered=sum(map(len,a['restored'].values())),inspections=[{k:t[k] for k in ('updated_bjt','S','F','D','verified','five_paired','live_environments','models','text','rate_h','queue_ms','eta')} for t in times])
if __name__=='__main__':
    data,summary=calculate()
    if '--write' in sys.argv:
        put('results/shards.csv',data);put('checks/metrics.json',summary)
    check(read('checks/metrics.json')==summary and Path('results/shards.csv').read_text()==data,'metrics readback')
    print(json.dumps(summary))
