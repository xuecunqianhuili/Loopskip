"""One shared queue. No model receives another lane's state or batch members."""
from jobs19 import *
import math
import sharing19, textserver19
from pilotqueue19 import select
G='robocasa_gr1'
P=('P42','BS2-42')
R=('F60','U36')
def drain(r,reason):
    key=locked_job(r['job'])
    path=CONTROL/'drain'/key
    if not path.is_file():
        write(path,dict(time=now(),worker=r.get('worker_pid'),why=reason))
        log(A/'logs/pressure.jsonl',dict(time=now(),pid=r['pid'],reason=reason,uuid=r['device']['uuid']))
def peer_pressure(d,live,net):
    # Recheck a *current* joint peak shortfall using this cycle's process tree.
    # B's separate after-checkpoint wishes do not signal present memory pressure.
    import pairlease19
    try:
        peer=admission19._peer_document()
        if not peer or not 0<=time.time()-peer['unix']<90:return
        req=peer.get('pressure',{}).get(d['uuid'])
        if not (req and req['uuid']==d['uuid'] and req['id']==d['id']
                and 'physical_shortfall_mib' in req and req['required_mib']==2100
                and req['shortfall_mib']>0):return
        ours=[r for r in live if r['device']['uuid']==d['uuid']]
        actual=admission19._charged(ours,[d])
        extra=sum(max(0,pairlease19.live_budget(r,d)-actual[r['pid']]) for r in ours)
        if net-extra<req['required_mib']:
            return dict(type='release newest service for peer headroom',request=req,
                        projected_mib=net-extra,peer_time=peer['time'])
    except sharing19.ERRORS:return
def check_pressure(devices,live):
    import textpool19
    for d in devices:
        rows=[r for r in live if r['device']['uuid']==d['uuid'] and r['job']['stage']=='score']
        aux=next((r for r in live if r['device']['id']==d['id'] and r['job'].get('endpoint')=='second' and r['job']['stage']=='text'),None)
        if not rows and not aux:continue
        try:net=d['free_mib']-sharing19.peer_headroom(d)-admission19.pending_extra(d)
        except ValueError:continue
        gap=peer_pressure(d,live,net) if aux or len(rows)>1 else None
        if aux and (d['free_mib']<4500 or net<3000 or gap):
            alt=textpool19.check_live(live)
            if alt:
                users=[x for x in live if x['job'].get('text_instance')==alt['instance']]
                if users:
                    for u in users:drain(u,'secondary encoder memory pressure')
                else:textpool19.release(alt)
                pause=maybe(CONTROL/'aux_hold.json')
                if time.time()>pause.get('until',0):
                    write(CONTROL/'aux_hold.json',dict(time=now(),until=time.time()+540,reason='external memory pressure'))
                if not users:continue
        if not rows:continue
        if d['free_mib']<2300 or net<1400:
            newest=max(rows,key=lambda r:r['started'])
            drain(newest,dict(type='low free memory',free=d['free_mib'],net=net))
        elif gap and not aux and len(rows)>1:
            if not any((CONTROL/'drain'/locked_job(r['job'])).is_file() for r in rows):
                drain(max(rows,key=lambda r:r['started']),gap)
        elif net>=5000:
            # A disappearing external context can give a short low-memory
            # sample. Withdraw only our own pressure flag if both peak budgets
            # fit again. No exited lane is reset or reopened by this operation.
            import pairlease19,external19
            budget=sum(pairlease19.live_budget(r,d)
                       for r in live if r['device']['id']==d['id'])
            current=sum(int(x['memory'].split()[0]) for x in d['jobs'] if x['owner']=='R19A')
            spare=net-max(0,budget-current)-external19.reserve(d)
            if spare<3000:continue
            for r in rows:
                marker=CONTROL/'drain'/locked_job(r['job'])
                flag=maybe(marker)
                why=flag.get('why')
                if (isinstance(why,dict) and why.get('type')=='low free memory'
                        and flag.get('worker')==r.get('worker_pid')):
                    marker.rename(CONTROL/('history_drain_cancelled_'+str(r['worker_pid'])+'_'+str(time.time_ns())))
                    log(A/'logs/pressure.jsonl',dict(time=now(),pid=r['pid'],uuid=d['uuid'],
                        reason=dict(type='headroom recovered',spare_mib=spare)))
def sortkey(dev):
    try:head=dev['free_mib']-sharing19.peer_headroom(dev)-admission19.pending_extra(dev)
    except ValueError:head=0
    return (head,-dev['id'])
def tail_cost(live,todo,backlog):
    # Remaining work on the last simulator can be much shorter than the cost
    # of advancing the native RNG again. Use the measured cost before draining.
    if not backlog:return
    pending={(q['case'],q['cell']):q for q in todo}
    for r in live:
        if r['job']['stage']!='score':continue
        items=r['job']['items']
        left=[pending[(x['case'],x['cell'])] for x in items if (x['case'],x['cell']) in pending]
        if not left or 2*len(left)>=len(items) or len(backlog)<len(items):continue
        if (CONTROL/'drain'/locked_job(r['job'])).exists():continue
        from tune19 import indexes
        import statistics
        rows=indexes()
        # Compare simulator-seconds freed to a conservative cold-start estimate.
        samples=[x for x in rows if x['pid']==r['worker_pid'] and x['setup_s']<60]
        if len(samples)<10:continue
        duration=statistics.median(x['episode_s']+x['setup_s'] for x in samples)
        cost=max(18,statistics.median(x['setup_s'] for x in samples))
        freed=(len(items)-len(left))*max(a['stop']-a['start'] for a in left)*duration
        restart=len(items)*150+sum((x['start']+1)*cost for x in left)
        if freed>2*restart:
            drain(r,dict(type='refill exhausted lanes',idle_lane_seconds=freed,restart_lane_seconds=restart))
            return

def balanced(backlog,n):
    # Keep a short resumed tail out of a model group of long new tasks.
    if n<2 or len(backlog)<=n:return backlog[:n]
    # Restore a matched interrupted pair ahead of untouched reference tasks.
    for a in backlog:
        if a['case'] not in P or a['start']==0:continue
        b=next((x for x in backlog if x['cell']==a['cell'] and x['case'] in P and x['case']!=a['case']),None)
        if b is not None:return ([a,b]+[x for x in backlog if x not in (a,b)])[:n]
    first=backlog[0]['start']
    same=[x for x in backlog if abs(x['start']-first)<=4]
    if len(same)>=n:return same[:n]
    return backlog[:n]

def replacement(d,peers):
    # When two independent models share a GPU, a completed full shard is
    # replacement capacity. Do not reduce a four-lane vacancy to a one-lane probe.
    if not peers:return 0
    first=min(r['started'] for r in peers)
    last=max(r['started'] for r in peers)
    for path in sorted((CONTROL/'history').glob(G+'-score-*.json'),key=lambda q:q.stat().st_mtime,reverse=True):
        if path.stat().st_mtime<last:break
        r=read(path)
        if r['device']['uuid']!=d['uuid'] or r['stop']<first:continue
        if r['code'] or time.time()-r['stop']>600:return 0
        jobs=r['job']['items']
        # A safe encoder handoff keeps the same measured capacity. Do not
        # charge it the stability wait used for a genuinely new lane.
        reason=maybe(CONTROL/'drain'/locked_job(r['job']))
        if (len(jobs)==1 and r.get('observed_commits',0) and reason.get('worker')==r.get('worker_pid')
                and isinstance(reason.get('why'),dict)
                and reason['why'].get('type')=='rebalance next shard across verified text encoders'):
            return 1
        if not all((A/'results'/G/x['case']/'rows'/f"{x['cell']:03}-{x['stop']-1:03}.json").is_file() for x in jobs):return 0
        return len(jobs)
    return 0
def tasks(todo,live):
    busy=[q for r in live if r['job']['stage']=='score' for q in r['job'].get('items',[r['job']])]
    occupied={(q['cell'],q['case']) for q in busy}
    missing=[x for x in todo if (x['cell'],x['case']) not in occupied]
    # After the primary pair is complete, start the longest unassigned
    # native streams first. Leave short resumed streams for later vacancies.
    # A stream always resumes at the first missing reset in its own task.
    if not any(x['case'] in P for x in todo):
        return sorted(missing,key=lambda x:(x['start']-x['stop'],x['cell'],R.index(x['case'])))
    working=sum(q['case'] in P for q in busy)
    refs=len(busy)-working
    out=[]
    while missing:
        family=R if working>=4 and refs*3<working else P
        # Keep the other half of an already started pair close to its mate.
        def order(v):
            row=(v['cell'],v['case'])
            mates=P if v['case'] in P else R
            partner=(row[0],mates[1-mates.index(v['case'])])
            return (v['case'] not in family,partner not in occupied,-v['start'],row[0],mates.index(row[1]))
        chosen=min(missing,key=order)
        out.append(chosen);missing.remove(chosen)
        occupied.add((chosen['cell'],chosen['case']))
        if chosen['case'] in P:working+=1
        else:refs+=1
    return out

def limits(d,live):
    hist=maybe(parallel19.history(d['uuid'],False))
    if hist.get('pause_until',0)>time.time() and hist.get('last_failure') and not any(r['device']['uuid']==d['uuid'] and (r.get('observed_commits') or 0)>1 for r in live):return 1
    setting=maybe(CONTROL/'tuning.json')
    wanted=setting.get('lanes',{}).get(str(d['id']),hist.get('next',4))
    # Separate services are admitted only after the first has a throughput sample.
    peers=[x for x in live if x['device']['uuid']==d['uuid'] and x['job']['stage']=='score']
    if peers:
        if time.time()<maybe(CONTROL/'aux_hold.json').get('until',0):return 0
        vacancy=replacement(d,peers)
        if vacancy:return vacancy
        if not all((x.get('observed_commits') or 0)>=2*len(x['job']['items']) for x in peers):return 0
        used=sum(len(x['job']['items']) for x in peers)
        observed=maybe(CONTROL/'adaptive.json')
        if observed.get('extra_hold') or observed.get('stable_s',0)<150:return 0
        wanted=max(1,math.ceil(used*.25))
    return wanted

def dispatch(gpus,alllive,failed,todo,need_timing):
    live=[r for r in alllive if r.get('campaign')=='gr1_fresh']
    __import__('external19').update(gpus)
    check_pressure(gpus,live)
    from tune19 import tune
    metrics=tune(gpus,live)
    import textpool19
    alt=textpool19.check_live(live)
    server=textserver19.ready()
    broken=failed or any(p.stem.endswith(('-integrity','-score','-text')) for p in (CONTROL/'blocked').glob('*.json'))
    active=[r for r in live if r['job']['stage']=='score']
    if alt and time.time()<maybe(CONTROL/'aux_hold.json').get('until',0) and not textpool19.load(active,alt):
        textpool19.release(alt)
        alt=None
    if broken or (CONTROL/'STOP').exists():
        for r in active:drain(r,'operator or integrity')
        if server and not active:(CONTROL/('stop_text.'+server['instance'])).touch()
        if not active:textpool19.release(alt)
        return False
    if need_timing and (active or not todo) and not any(r['job']['stage'] in ('timing','placement') for r in alllive):
        # An otherwise free verified device can establish residency before its B1 run.
        pool=[d for d in gpus[::-1] if d['idle'] and d['id']!=2 and
              all((A/'checks'/G/group/(d['uuid']+'.json')).is_file() for group in ('gates','request_gates'))]
        def proof(d):return (A/'checks'/G/'resident_v1'/(d['uuid']+'.json')).is_file()
        for d in sorted(pool,key=proof,reverse=True):
            j=dict(domain=G,stage='timing' if proof(d) else 'placement')
            if j['stage']=='placement' and (CONTROL/'blocked'/(G+'-placement.json')).is_file():continue
            if eligible(d,j) and spawn(j,d):return True
    if not todo:
        if server and not active:(CONTROL/('stop_text.'+server['instance'])).touch()
        if not active:textpool19.release(alt)
        return False
    backlog=tasks(todo,live)
    if not backlog:
        # Last cohort. Every remaining simulator is pinned to its own text
        # instance, so the extra encoder may exit as soon as its last lease ends.
        if alt and not textpool19.load(active,alt):textpool19.release(alt)
        return False
    test=dict(domain=G,stage='score',remote=True,items=[backlog[0]])
    if not server and alt:server=alt
    if not server:
        if any(x['job']['stage']=='text' for x in live):return False
        eligible_text=select(gpus,alllive,dict(domain=G,stage='text'))
        # Preserve cards with enough spare memory for many simulators.
        if not (CONTROL/'graphtext_disabled.json').exists():
            import graphtext19
            for d,j in select(gpus,alllive,dict(domain=G,stage='text',graphtext=True)):
                if not graphtext19.approved(d['uuid']):continue
                if not select(gpus,alllive,test,[d['id']]):continue
                if spawn(j,d):return True
        for d,j in sorted(eligible_text,key=lambda q:sortkey(q[0])):
            if not select(gpus,alllive,test,[d['id']]):continue
            if spawn(j,d):return True
        return False
    if not any(r.get('worker_pid')==server['pid'] and r['job']['stage']=='text' for r in live):return False
    if not alt and textpool19.start(gpus,alllive,active,metrics,server):return True
    if alt and time.time()>=maybe(CONTROL/'aux_hold.json').get('until',0):
        textpool19.steer(alt,active,drain)
        server=textpool19.route(server,alt,active)
    probe=CONTROL/'contact_started.json'
    if not probe.exists() and not any(x['job']['stage']=='pilot' for x in live):
        job=dict(domain=G,stage='pilot',contact_only=True,remote=True,case='P42',cell=0,start=0,stop=1)
        for d,j in select(gpus,alllive,job):
            if spawn(j,d):
                write(probe,dict(time=now(),device=d['id']),seal=True)
                return True
    if not (CONTROL/'graph_bench_start.json').exists() and not any(x['job']['stage']=='textbench' for x in live):
        # Only use separately available capacity. Never displace active rollouts or training.
        for d,j in select(gpus,alllive,dict(domain=G,stage='textbench')):
            if spawn(j,d):
                write(CONTROL/'graph_bench_start.json',dict(time=now(),device=d['id']),seal=True)
                return True
    opts=[]
    rel=sig(parallel19.release())
    import packing19
    # Prefer an ordinary additional service when it fits. Resize only a completed
    # episode shard if no whole new service fits anywhere.
    options=select(gpus,alllive,test)
    change=packing19.running(metrics,active,gpus,not options and len(backlog)>=2)
    if not change:tail_cost(active,todo,backlog)
    if packing19.place(change,gpus,alllive,backlog,server,rel):return True
    for d,base in options:
        if change and change['stage']=='boundary' and change['gpu']==d['id']:continue
        if not alt and any(r['job']['stage']=='text' and r['job'].get('endpoint')=='second' for r in live):
            if any(r['device']['id']==d['id'] for r in live):continue
        n=limits(d,live)
        cooldown=maybe(CONTROL/'aux_hold.json')
        if time.time()<cooldown.get('until',0) and str(d['id']) in cooldown.get('prior',{}):
            n=min(n,cooldown['prior'][str(d['id'])])
        if n<1:continue
        for k in range(min(n,len(backlog)),0,-1):
            items=balanced(backlog,k)
            j=dict(items[0],remote=True,items=items,release=rel,text_instance=server['instance'])
            textpool19.apply(j,server)
            for key in ['with_A','with_B']:
                if base.get(key):j[key]=True
            peers=[r for r in live if r['job']['stage']=='score' and r['device']['uuid']==d['uuid']]
            if peers and not replacement(d,peers):
                j['increment']=metrics['rate']
            if not eligible(d,j):continue
            opts.append(((not j.get('with_A'),k,d['id']),d,j));break
    for _,d,j in sorted(opts,reverse=True,key=lambda t:t[0]):
        if spawn(j,d):return True
    return False
