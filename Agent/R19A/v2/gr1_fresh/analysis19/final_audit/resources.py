"""Reconstruct dispatch, operational time and workload without accessing a simulator."""
import datetime
from recount import *
def span(runs):
    end=elapsed=0.
    for a,b in sorted((r['started'],r['stop']) for r in runs):
        elapsed+=max(0,b-max(a,end))
        end=max(end,b)
    return elapsed
def main():
    data=read(D/'ledger.json')
    raw=data['raw']
    entries=[x for group in raw.values() for x in group.values()]
    h=[read(f) for f in (A/'control/history').glob('*.json')]
    assert all(x['job']['domain']==G for x in h)
    score=[x for x in h if x['job']['stage']=='score']
    def physical(jobs):
        return sum(span([x for x in jobs if x['device']['uuid']==uid]) for uid in {x['device']['uuid'] for x in jobs})/3600
    t0=data['release_unix']
    t1=max(x['finish'] for x in entries)
    assert read(D/'recheck.json')['wall_s_release_to_last_commit']==t1-t0
    events=sorted(e for x in entries for e in [(x['finish']-x['elapsed'],1),(x['finish'],-1)])
    times=[];active=0
    for t,n in events:
        active+=n;times.append((active,t))
    def clock(t):
        return datetime.datetime.fromtimestamp(t,datetime.timezone(datetime.timedelta(hours=8))).strftime('%H:%M:%S')
    w=[]
    for f in sorted((A/'control/windows').glob('*.json')):
        a=signed(f)
        if not t0<=a['unix']<=t1+120:continue
        t=a['unix']
        actual=sum(t-1200<r['finish']<=t for r in entries)
        w.append(dict(end=clock(t),file=f.name,archived=a['rate']['commits'],recount=actual,
                     active=[u['sim_processes'] for u in a['devices']], cpu=a['host'].get('busy')))
    profile={}
    for c in C:
        lat=[];enc=Counter()
        for p in sorted((R/c/'rows').glob('*.json')):
            for q in read(p)['data']['plans']:
                lat.append(q['seconds']*1000)
                enc[q['remote_text']['pid']]+=1
        assert len(lat)==72000
        profile[c]=dict(planning_ms=np.mean(lat),quantiles_ms=np.percentile(lat,[50,95]).tolist(),services=enc)
    info=dict(hist=len(h),scored_jobs=len(score),hours_all=physical(h),hours_score=physical(score),
              hours_leases=sum(x['stop']-x['started'] for x in h)/3600,wall_s=t1-t0,
              union_score_s=span(score),first=clock(t0),last=clock(t1),windows=w,profile=profile,
              service_peak=max(r['peak_mib'] for r in score),interval_peak=max(times)[0],
              gpus=[dict(id=i,rows=sum(x['gpu']==i for x in entries),score_h=physical([x for x in score if x['device']['id']==i]),
                    all_h=physical([x for x in h if x['device']['id']==i])) for i in range(8)])
    dump('resources.json',info)
    print({k:v for k,v in info.items() if k not in ('windows','gpus')})
    print([r for r in w if r['archived']!=r['recount']])
if __name__=='__main__': main()
