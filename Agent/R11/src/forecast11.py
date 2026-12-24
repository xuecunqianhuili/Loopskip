"""Operational ETA only. No scores, actions or decisions feed back into inference."""
from common import OUT, LOG, read, save
from collections import defaultdict
import datetime as dt
import time
def estimate():
    live=read(LOG/'eval_live.json')
    if live['stage']!='formal':return live
    case=live['case']
    ref=OUT/'review/eight_gpu/recordings/C3_S42'
    p=OUT/'runtime/reference_requests_42.json'
    if not p.exists():
        sizes={}
        for f in ref.glob('wave*.json'):
            rows=read(f)['rows']
            sizes[str(rows[0]['wave'])]=max(r['requests'] for r in rows)
        assert len(sizes)==500
        save(p,sizes)
    sizes=read(p)
    q=defaultdict(list)
    for w in read(OUT/'plans/manifest.json')['protocol']['waves']:
        q[w['worker']].append(w['wave'])
    done=defaultdict(dict)
    for f in sorted((OUT/'recordings'/case).glob('wave*.json')):
        entry=read(f)
        r=entry['rows'][0]
        done[r['worker']][r['wave']]=entry['wave_s']
    now=dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    detail=[]
    for worker,ws in sorted(q.items()):
        observed=done[worker]
        if not observed:continue
        missing=[w for w in ws if w not in observed]
        norm=sum(sizes[str(w)] for w in observed)
        remaining=sum(sizes[str(w)] for w in missing)
        forecast=remaining*sum(observed.values())/norm
        detail.append(dict(worker=worker,done=len(observed),goal=len(ws),remaining_min=round(forecast/60,1)))
    eta=max((r['remaining_min'] for r in detail),default=None)
    if len(detail)<8 or live['waiting_workers']:eta=None
    res=dict(bjt=now.isoformat(timespec='seconds'),case=case,reference='Archived S42 per-wave max requests, scaled by current seconds per reference request within worker; operations only',elapsed_min=round(live['wall_s']/60,1),forecast_bjt=None if eta is None else (now+dt.timedelta(minutes=eta)).isoformat(timespec='minutes'),details=detail)
    save(LOG/'forecast_live.json',res)
    return res
if __name__=='__main__':print(estimate())
