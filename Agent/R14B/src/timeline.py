"""Intervals in Unix seconds, with overlaps explicitly preserved or merged as indicated."""
from acceptance import *
def stamp(x):
    return datetime.datetime.fromisoformat(x).timestamp()
def merge(pairs):
    spans=[]
    for a,b in sorted(pairs):
        assert a<=b
        if spans and spans[-1][1]>=a:spans[-1][1]=max(spans[-1][1],b)
        else:spans.append([a,b])
    return spans
def summarise(seq):
    m=merge(seq)
    return dict(start_bjt=bj(m[0][0]) if m else None,end_bjt=bj(m[-1][1]) if m else None,
                duration_s=sum(y-x for x,y in m),intervals=len(m))
def build():
    p=R/'timeline.json'
    if p.exists():return read(p)
    start=read(RT/'start.json')
    audited=time.time()
    step=read(C/'step0.json')
    sessions=[read(f) for f in L.glob('*/*/*/session.json')]
    gates=[(s['start'],s['last']) for s in sessions if s['stage']!='formal']
    stages=[(s['start'],s['last']) for s in sessions]
    resident=[]
    for s in sessions:
        for v in s['workers'].values():
            resident.append([v['start'],v.get('end',s['last'])])
    # Only count time without a resident during a live queue period.
    free=[]
    for a,b in merge(stages):
        last=a
        for i,j in merge(resident):
            if j<=a or i>=b:continue
            if i>last:free.append([last,min(i,b)])
            last=max(last,j)
        if last<b:free.append([last,b])
    for q in (L/'replay').glob('gpu*_events.jsonl'):
        evs=lines(q)
        if evs:gates.append((evs[0]['stamp_ns']*1.e-9,evs[-1]['stamp_ns']*1.e-9))
    accepted=[(int(r['start_unix_ns'])*1e-9,int(r['end_unix_ns'])*1e-9) for r in rows('wave_devices') if r['case'] in read(A/'frozen.json')['priority']]
    assert len(accepted)==5000
    bench=[]
    events=lines(L/'bench.jsonl')
    for i,v in enumerate(events):
        if v['event']=='start':
            end=next(x for x in events[i+1:] if x['event'] in ('measured','exception'))
            bench.append((stamp(v['utc']),stamp(end['utc'])))
    audit_begin=read(RT/'verify_start.json')['time']
    result=dict(preparation=summarise([(start,stamp(step['end']))]),cold_and_replay=summarise(gates),waiting_without_resident=summarise(free),
        queue_wait_sum_s=sum(s['wait_s'] for s in sessions),scoring=summarise(accepted),timing=summarise(bench),
        audit=summarise([(audit_begin,audited)]),total=summarise([(start,audited)]),
        gpu_active_s=sum(float(r['gpu_active_s']) for r in rows('summary') if r['reused']=='False'),
        source='original accepted wave intervals, benchmark sessions, step0, scheduler journals, first successful independent audit')
    write(p,result)
    return result
