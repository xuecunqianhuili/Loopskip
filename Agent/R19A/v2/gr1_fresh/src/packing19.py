"""Increase independent B1 streams within a single verified model at episode boundaries.

Only the existing dispatch cycle makes decisions or starts workers. A proposal must
pass the same live admission under UUID and admission locks as an ordinary launch.
"""
from base19 import *
import pressure19,tune19
STATE=A/'control/packing.json'
HISTORY=A/'logs/packing.jsonl'
G=tune19.G

def save(state):
    state=dict(state,updated=now())
    write(STATE,state)
    log(HISTORY,state)
    return state

def hold(state,reason,t,delay=1200,**kw):
    return save(dict(stage='observe',reason=reason,until=t+delay,previous=state.get('target'),**kw))

def headroom(m):
    # Use the lower envelope after B's peak and launch reservations.
    path=A/'logs/adaptive.jsonl'
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-256000))
        if f.tell():f.readline()
        samples=[json.loads(s) for s in f if s.endswith(b'\n')]
    sampled=[q for q in samples if q['time']>=m['time']-360 and q['topology']==m['topology']]
    if len(sampled)<5:return {}
    return {k:min(q['devices'][k]['head']+q['devices'][k]['guarded'] for q in sampled)
            for k in m['devices'] if all(q['devices'][k]['head'] is not None for q in sampled)}

def offer(m,active,gpus,rows,t):
    if m['extra_hold'] or m.get('addition') or m['stable_s']<1380 or not active:return
    if m['host'].get('busy',1)>=.95 or m['host']['psi']>=32:return
    if m['encoding_busy']>=.94 or t-m['time']>55:return
    before=tune19.interval_rate(rows,t-1200,t)
    if before['lanes']!=m['n'] or before['observed_intervals']<4*m['n']:return
    available=headroom(m)
    candidates=[]
    for r in active:
        gpu=r['device']['id'];k=str(gpu);pid=str(r.get('worker_pid'))
        v=m['devices'][k]
        if k not in available or len(v['workers'])!=1 or pid not in m['topology']:continue
        if m['topology'][pid][0]!=gpu or v['lanes']!=len(r['job']['items']):continue
        if r.get('min_free_mib',0)<5000 or r.get('observed_commits',0)<4*v['lanes']:continue
        if not r['job'].get('remote') or not pressure19.cooled(gpus[gpu]):continue
        n=v['lanes']+1
        ask=pressure19.required(dict(stage='score',domain=G,remote=True,items=[None]*n),gpus[gpu])
        margin=available[k]-ask
        if margin<0:continue
        candidates.append((margin,gpu,pid,n,ask))
    if not candidates:return
    margin,gpu,pid,n,ask=max(candidates)
    return dict(stage='boundary',time=t,gpu=gpu,old_pid=pid,previous_size=n-1,target=n,
                total=m['n'],requested_mib=ask,margin_mib=margin,before=tune19.rate(rows,t-1200,t),
                intervals=before,peer=m['peer'],cpu=m['host']['busy'],encoding=m['encoding_busy'])

def running(m,active,gpus,can_try):
    """Return a transition record or None. No partial launches and no forced exit."""
    q=maybe(STATE)
    stage=q.get('stage','observe')
    if stage=='decision':
        hold(q,q['result'],time.time())
        return
    t=time.time()
    if stage=='observe':
        if q.get('wait_for_turnover')==m.get('topology'):return
        if not can_try or t<q.get('until',0) or m.get('stable_s',0)<1380:return
        if t-q.get('checked',0)<30:return
        if any((A/'control/drain'/__import__('jobs19').locked_job(r['job'])).exists() for r in active):return
        rows=tune19.indexes()
        candidate=offer(m,active,gpus,rows,t)
        if not candidate:
            write(STATE,dict(q,stage='observe',checked=t))
            return
        q=save(candidate)
        stage=q['stage']
    card=[r for r in active if r['device']['id']==q['gpu']]
    if stage=='boundary':
        old=next((r for r in card if str(r.get('worker_pid'))==q['old_pid']),None)
        if old:
            from dispatch19 import drain
            drain(old,dict(type='change shared model lane count at next full commit',target=q['target']))
            return q
        if not card:
            if t>q['time']+540:
                hold(q,'resume by ordinary admission',t)
                return
            return q
        if q.get('rollback'):
            hold(q,'reduced at next boundary',t,2400)
            return
        if len(card)!=1 or len(card[0]['job']['items'])!=q['target']:
            hold(q,'capacity changed at boundary',t)
            return
        if not card[0].get('worker_pid'):return q
        return save(dict(q,stage='measuring',pid=str(card[0]['worker_pid']),start=card[0]['started']))
    if stage!='measuring':return
    if not any(str(r.get('worker_pid'))==q['pid'] for r in card):
        hold(q,'service exited during observation',t)
        return
    if not q.get('steady'):
        # Native resume must advance the reset RNG stream to the first missing
        # identity. Count distinct submitting streams, not a fast lane's repeats.
        if t-q.get('checked',0)<20:return q
        rows=tune19.indexes()
        first={}
        for x in rows:
            if str(x['pid'])!=q['pid'] or x['finished_s']<q['start']:continue
            stream=x['c']+':'+x['k'].split('-')[0]
            first[stream]=min(first.get(stream,t),x['finished_s'])
        q.update(first_commit=first,checked=t)
        if len(first)<q['target']:
            write(STATE,q)
            return q
        steady=max(first.values())
        return save(dict(q,steady=steady,all_submitted_s=steady-q['start']))
    # Startup is charged separately. Allow a complete rolling window, except a clear regression.
    if t-q['steady']<600 or t-q.get('checked',0)<30:return q
    rows=tune19.indexes()
    begin=max(q['steady'],t-1200)
    after=tune19.rate(rows,begin,t)
    intervals=tune19.interval_rate(rows,begin,t)
    gain=after['hourly']/q['before']['hourly']-1
    trend=intervals['hourly']/q['intervals']['hourly']-1
    comparable=intervals['lanes']==m['n']==q['total']+1 and intervals['observed_intervals']>=2*m['n']
    updated=dict(q,checked=t,after=after,after_intervals=intervals,gain=gain,trend=trend,
                 inclusive=tune19.rate(rows,q['time'],t),peer_after=m['peer'])
    if comparable and gain<-.05 and trend<-.05:
        return save(dict(updated,stage='boundary',rollback=True,time=t,old_pid=q['pid'],target=q['previous_size']))
    if t-begin<1199:
        write(STATE,updated)
        return updated
    result='unmatched capacity' if not comparable else 'positive' if gain>.03 and trend>.03 else 'plateau'
    save(dict(updated,stage='decision',result=result))
    # If replaying early resets ate the steady-state gain, take further increases
    # at natural shard turnover instead of cycling a hot service again.
    economical=result=='positive' and updated['inclusive']['hourly']>q['before']['hourly']
    hold(q,result,t,60 if economical else 2400,after=after,trend=trend,gain=gain,
         wait_for_turnover=None if economical else m['topology'])

def place(q,gpus,live,backlog,server,release):
    from pilotqueue19 import select
    from jobs19 import spawn
    if not q or q['stage']!='boundary':return False
    gpu=q['gpu']
    if any(r['device']['id']==gpu for r in live):return False
    target=min(q['target'],len(backlog))
    if not target:return False
    for n in range(target,0,-1):
        j=dict(backlog[0],remote=True,items=backlog[:n],release=release,text_instance=server['instance'])
        __import__('textpool19').apply(j,server)
        for d,job in select([gpus[gpu]],live,j):
            if spawn(job,d):return True
    return False
