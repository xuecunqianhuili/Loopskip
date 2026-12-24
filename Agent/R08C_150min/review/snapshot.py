"""Read only progress. Uses no successes and projects time for remaining waves from B timings."""
from guard import P,read,now,B
import time,json,statistics
from runner import elapsed
s=read('STATUS.json');p=read('runtime/progress.json')
m=read('runtime/permit.json')
print(now()[:19],s['state'],p.get('current'),p.get('phase'),'t_min',round(elapsed()/60,2),'GPU remaining min',round((8700-elapsed())/60,2))
print('commits',s['by_config'],'live',round(s['episodes_hour']),'ep/hr, last update',s['updated'][:19])
if m:print('lease age',round(time.monotonic()-m['stamp'],1),'step',m['step'],'min_free_mib',min(x['free'] for x in m['devices'].values()))
if s.get('blocking'):print(s['blocking'][:250])
if s.get('phase')=='formal' and p['phase']=='formal':
    i=p['current']
    base='A'+str(int(i[1])%2)
    spans=[]
    for w in range(7):
        est=got=todo=0.;n=0
        for ix in range(w,500,7):
            f=P('checkpoints',i,f'clock-{ix:04d}.json')
            bf=B/'checkpoints'/base/f.name
            if not bf.exists():continue
            v=read(bf);v=v['ended']-v['started']
            if f.exists():
                z=read(f);n+=1;got+=z['ended']-z['started'];est+=v
            else:todo+=v
        if n:
            spans.append((n,round(got/est,3),round(todo*got/est/60,1)))
    print('worker (waves, time ratio to B, remaining min)',spans)
    if len(spans)==7:
        print('forecast for group',now(time.time()+max(v[2] for v in spans)*60)[:19])
latest=json.loads(P('logs/children.jsonl').read_text().splitlines()[-1])['log']
if P(latest).exists() and P(latest).stat().st_size:print(P(latest).read_text().splitlines()[-1][:170])
