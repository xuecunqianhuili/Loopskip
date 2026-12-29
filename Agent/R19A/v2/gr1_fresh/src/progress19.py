"""Measure actual commits, lease duration, simulator time and queue gaps independently."""
from rollup import *
from collections import Counter
from recovery19 import frozen
from jobs19 import CONTROL
T='robotwin';G='robocasa_gr1'
def span(intervals,left,right):
    cur=left;out=0
    for a,b in sorted(intervals):
        if a>=right:break
        out+=max(0,min(b,right)-max(a,cur))
        cur=max(cur,b)
    return out
def seconds(n):
    return '待测' if n is None else f'{n:,.1f}'
def physical_hours(live,t):
    history=[read(p) for p in (CONTROL/'history').glob('*.json')]+live
    history=[r for r in history if r['job']['domain']==G]
    uu={r['device']['uuid'] for r in history}
    return {u:span(sorted((r['started'],r.get('stop',t)) for r in history if r['device']['uuid']==u),0,t)/3600 for u in uu}
def records(d):
    acc={}
    old={}
    for c in CASES:
        for k,row in (old.items() if c=='F60' else []):
            acc.setdefault(k,{})[c]=dict(pair=row['pairing_key'],task=row['task'],mode=row['mode'],reused=True)
        p=dest(d,c);cache=p/'wall_index.json'
        prior=maybe(cache);index={}
        for path in (p/'rows').glob('*.json'):
            k=path.stem
            st=path.stat()
            stamp=[st.st_size,st.st_ino,st.st_mtime_ns,st.st_ctime_ns]
            if k in prior and 'steps' in prior[k]:
                check(prior[k]['stamp']==stamp,'immutable row changed '+str(path))
                item=prior[k]
            else:
                x=signed(path)
                check(x['domain']==d and x['route']=='E-'+c and x['id']==k,'foreign row')
                check(all(u.get('t5_calls')==1 and u.get('request_src')==sha(A/'src/request19.py') for u in x['plans']),'request isolation')
                check(x['steps']==len(x['commands']) and x['queries']==len(x['plans'])==x['graph_replays'],'execution count')
                import placement19
                import parallel19
                item=dict(parallel_envs=parallel19.verify_row(x),placement=placement19.check_row(x),stamp=stamp,pair=x['pairing_key'],reused=False,task=x['task'],mode=x['mode'],finished_s=x['finished_s'],episode_s=x['episode_s'],
                    setup_s=x['setup_s'],simulation_wait_s=x['simulation_wait_s'],planning_s=x['planning_s'],steps=x['steps'],queries=x['queries'],queue_s=sum(q.get('queue_s',0) for q in x['plans']),gpu=x['hardware']['id'],pid=x['producer_pid'])
            check(c not in acc.setdefault(k,{}),'duplicate key '+k)
            index[k]=item;acc[k][c]=item
        check(set(prior)<=set(index),'missing committed row')
        if index!=prior:write(cache,index)
    expected=[f'{i:03}-{j:03}' for i in range(100 if d==T else 24) for j in range(2 if d==T else 50)]
    check(set(acc)<=set(expected),'out of split')
    for k,m in acc.items():check(len({a['pair'] for a in m.values()})==1,'pair mismatch '+k)
    linked={c:sum(c in v and 'BS2-42' in v for v in acc.values()) for c in CASES[:-1]}
    write(A/'results'/d/'remaining.json',dict(paired_BS2=linked,missing={c:[k for k in expected if c not in acc.get(k,{})] for c in CASES}))
    return acc,linked
def metrics(live,t,waiting):
    hist=[read(p) for p in (CONTROL/'history').glob('*.json')]+live
    start=maybe(CONTROL/'RELEASE.json').get('data',{}).get('unix',(CONTROL/'scope.json').stat().st_mtime)
    rates={};latest=start
    screen=[]
    for d in [G]:
        acc,linked=records(d)
        runs=[x for x in hist if x['job']['domain']==d]
        spans=[(x['started'],x.get('stop',t)) for x in runs]
        score=[(x['started'],x.get('stop',t)) for x in runs if x['job']['stage']=='score' and any(f in x['cmd'] for f in ('src/engine19.py',))]
        expert=[(x['started'],x.get('stop',t)) for x in runs if x['job']['stage']=='expert']
        allrows=[x for v in acc.values() for x in v.values() if not x['reused']]
        evidence=[start]+[x['finished_s'] for x in allrows]+[x.get('stop',start) for x in runs if x['job']['stage']=='gate' and x.get('code')==0]
        evidence.extend(p.stat().st_mtime for p in (A/'checks'/d).glob('*.json'))
        evidence.extend(p.stat().st_mtime for p in (A/'latency'/d/'inputs').glob('*.json'))
        evidence.extend(p.stat().st_mtime for p in (A/'latency/attempts'/d).glob('*/*.jsonl') if p.stem in ('plain','replay'))
        if d==T:
            evidence.extend(p.stat().st_mtime for p in screen)
            evidence.extend(p.stat().st_mtime for p in (TW/'attempts').glob('*/*.json'))
            evidence.extend(p.stat().st_mtime for p in (TW/'root_poses').glob('*.json'))
        domain_last=max(evidence)
        latest=max(latest,domain_last)
        l=max(t-7200,min([a for a,b in score]+[t]))
        recent=[x for x in allrows if l<=x['finished_s']<=t]
        elapsed=max(0,t-l)
        rate=len(recent)*3600/elapsed if recent and elapsed>0 else None
        left=TOTAL[d]*4-sum(len(v) for v in acc.values())
        eta=left*3600/rate if rate else (0 if left==0 else None)
        details={}
        for c in CASES:
            seq=[v[c] for v in acc.values() if c in v and not v[c]['reused']]
            details[c]=dict(done=len(seq),queries=sum(x['queries'] for x in seq),modes=dict(Counter(x['mode'] for x in seq)),
                timed_s=sum(x['episode_s'] for x in seq),planning_s=sum(x['planning_s'] for x in seq),simulation_and_ipc_s=sum(x['simulation_wait_s'] for x in seq),
                setup_s=sum(x['setup_s'] for x in seq))
        window=max(t-7200,min([a for a,b in expert]+[t]))
        intervention=maybe(CONTROL/'screen_interruption.json') if d==T else {}
        if intervention:window=max(window,intervention['end'])
        sr=[a for a in screen if a.stat().st_mtime>=window] if d==T else []
        speed=len(sr)*3600/(t-window) if sr and t>window else None
        by_kind={}
        for stage in ('score','gate','pilot','text','textbench','timing','placement'):
            sruns=[x for x in runs if x['job']['stage']==stage]
            by_kind[stage]=dict(gpu_hours=sum(max(0,x.get('stop',t)-x['started']) for x in sruns)/3600,peak_mib=max([int(x.get('peak_mib',0)) for x in sruns]+[0]))
        previous=maybe(A/'results'/d/'resources.json')
        dt=max(0,min(180,t-previous.get('asof',start)))
        mem=previous.get('memory_wait_s',0)+(dt if previous.get('memory_blocked') else 0)
        if intervention and not previous.get('wait_reviewed'):
            mem=intervention['reconstructed_memory_wait_s']
        errors=sorted((CONTROL/'blocked').glob(d+'-*.json'))
        blocked=any('timing' not in q.name or left==0 for q in errors)
        stopped=previous.get('interruption_s',intervention.get('interruption_s',0))+(dt if previous.get('execution_blocked') else 0)
        from window19 import active_sims
        assignments=[j for j in live if j['job']['domain']==d and j['job']['stage']=='score']
        r=dict(asof=t,wait_reviewed=True,interruption_s=stopped,execution_blocked=blocked,
            last_evidence_s=domain_last,no_progress_s=max(0,t-domain_last),
            stalled=t-domain_last>=900 and not (A/'results'/d/'closed_loop.acceptance.json').exists() and not (A/'results'/d/'acceptance.json').exists(),committed=len(allrows),remaining=left,recent_count=len(recent),recent_window_s=elapsed,
            assigned_environments=sum(len(x['job'].get('items',[0])) for x in assignments),
            active_environments=sum(active_sims(x.get('worker_pid')) for x in assignments),
            weight_placement=dict(Counter(x.get('placement','layer-wise') for x in allrows)),
            distinct_tasks=len({q['task'] for q in recent}),paired_BS2=linked,paths=details,episodes_h=rate,eta_s=eta,screen_s=sum(b-a for a,b in expert),
            setup_s=sum(x['setup_s'] for x in allrows),planning_s=sum(x['planning_s'] for x in allrows),
            simulation_and_ipc_s=sum(x['simulation_wait_s'] for x in allrows),wall_score_s=span(score,start,t),
            memory_wait_s=mem,memory_blocked=waiting[d] and not blocked,off_service_s=t-start-span(spans,start,t),
            gpu_hours=sum(b-a for a,b in spans)/3600,leases=by_kind,expert_scenes_h=speed,
            screening_eta_s=0 if d==T and len(screen)==198 else max(0,198-len(screen))*3600/speed if speed else None,active_services=sum(x['job']['domain']==d and x['job']['stage']=='score' for x in live))
        if d==G and not left and len(allrows)==4800:
            import statistics
            end=max(x['finished_s'] for x in allrows)
            duration=end-start
            per_episode=[x['setup_s']+x['episode_s'] for x in allrows]
            r['closure_wall']=dict(release_unix=start,last_episode_unix=end,elapsed_s=duration,
               episodes_h=len(allrows)*3600/duration,equivalent_1200_s=duration/4,
               control_steps=sum(x['steps'] for x in allrows),plans=sum(x['queries'] for x in allrows),
               episode_mean_s=statistics.mean(per_episode),episode_median_s=statistics.median(per_episode))
        write(A/'results'/d/'resources.json',r)
        rates[d]=r
    return rates,latest
