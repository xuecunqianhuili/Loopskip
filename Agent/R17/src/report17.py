"""R17 numerical report, only after all official waves have passed independent audit.

Timing in this file is episode wall clock. The interleaved B1 measurement is
published separately by latency17. Token and action hashes remain in raw waves.
"""
import argparse, csv, io, json, math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from evalproto import D, checked, make, read, digest, atomic, target, PATHS
from history17 import identity

NAMES=['P42' if not u else ''.join(map(str,u)) for u in PATHS]
BASE=['BS2-42','R16','P42','F60','F150']
SUITES=['libero_spatial','libero_object','libero_goal','libero_10']
OUT=D/'results'
def mean(xs):return math.fsum(xs)/len(xs) if xs else None

def exact(w,l):
    if not w+l:return 1.
    return min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))

def pair_summary(name,rows,scope):
    rows=[r for r in rows if scope=='all' or r['suite']=='libero_10']
    n=len(rows)
    # Never infer a full comparison from a surviving subset of episodes.
    if n!=(2000 if scope=='all' else 500):return None
    tasks=defaultdict(list)
    common=[]
    for z in rows:
        tasks[z['suite'],z['task_id']].append(int(z['success'])-int(z['ref_success']))
        if z['success'] and z['ref_success']:common.append(z)
    assert all(len(v)==50 for v in tasks.values())
    rng=np.random.default_rng(42)
    net=np.zeros(20000,dtype='int64')
    w=l=0
    for key,d in sorted(tasks.items()):
        a,b=d.count(1),d.count(-1)
        w+=a
        l+=b
        # Exact draw from the empirical distribution of paired differences.
        counts=rng.multinomial(len(d),[a/len(d),b/len(d),(len(d)-a-b)/len(d)],size=len(net))
        net+=counts[:,0]-counts[:,1]
    low,high=np.percentile(net*100/n,[2.5,97.5])
    assert w-l==sum(z['success'] for z in rows)-sum(z['ref_success'] for z in rows)
    return dict(baseline=name,scope=scope,n=n,W=w,L=l,net=w-l,pp=(w-l)*100/n,
                low95_pp=float(low),high95_pp=float(high),p_exact=exact(w,l),
                common_success=len(common),common_failure=n-w-l-len(common),
                episode_s=mean([z['episode_s'] for z in common]),
                ref_episode_s=mean([z['ref_episode_s'] for z in common]))

def histories():
    records=read(D/'checks/history.json')
    hist={name:{} for name in BASE}
    for name in BASE:
        data=records[name]
        if not data['verified']:continue
        path=D/'review'/(name+'.json')
        assert digest(path)==data['rows_sha256']
        for r in read(path):
            k=tuple(r[f] for f in identity[:3])
            assert k not in hist[name]
            hist[name][k]=r
        assert len(hist[name])==data['verified']
    return hist

def resources(proof,prior):
    # On restart keep the same journal cutoff. Later read-only jobs have no
    # effect on the original wall time or cumulative device occupancy.
    sessions=[read(p) for p in sorted((D/'logs/R17/formal').glob('*/session.json'))]
    starts=[q['start'] for q in sessions]+[proof['start_unix_ns']*1e-9]
    ends=[q['last'] for q in sessions]+[proof['end_unix_ns']*1e-9]
    wall=max(ends)-min(starts)
    net=sum(q['net_s'] for q in sessions)
    wait=sum(q['wait_s'] for q in sessions)
    data=(D/'logs/jobs.jsonl').read_bytes()
    cutoff=prior['jobs_bytes'] if prior else data.rfind(b'\n')+1
    entries=[json.loads(line) for line in data[:cutoff].splitlines()]
    launched={r['log']:r for r in entries if 'argv' in r}
    hours=Counter()
    times=defaultdict(list)
    for r in entries:
        if 'elapsed' not in r:continue
        job=r['job'].split('_gpu')[0]
        start=launched[r['log']]
        argv=start['argv']
        if 'src/collect17.py' in argv:job='collection_'+argv[argv.index('src/collect17.py')+2]
        if r.get('gpu') is not None:hours[job]+=r['elapsed']/3600
        times[job].append((start['unix'],r['unix']))
    elapsed={k:max(b for a,b in spans)-min(a for a,b in spans) for k,spans in times.items()}
    finished={r['log'] for r in entries if 'elapsed' in r}
    collect={}
    log=D/'logs/collection_stages.jsonl'
    collect_log=log.read_bytes() if log.exists() else b''
    span=prior['collection_bytes'] if prior else collect_log.rfind(b'\n')+1
    if span:
        for text in collect_log[:span].splitlines():
            x=json.loads(text)
            key=x['mode']
            item=collect.setdefault(key,dict(wall_s=0.,wait_s=0.,gpu_h=hours['collection_'+key]))
            item['wall_s']+=x['end']-x['start']
            item['wait_s']+=x['wait_s']
            item['counts']=x['final']
            item['from_checkpoint']=item.get('from_checkpoint',x['initial'])
            seconds=max(item['wall_s']-item['wait_s'],1.e-9)
            count=item['counts']
            initial=item['from_checkpoint']
            item['per_hour']=3600*(count['n']-initial.get('n',0))/seconds
            item['control_steps_per_s']=(count['steps']-initial.get('steps',0))/seconds
    return dict(eval_wall_s=wall,active_s=net,waiting_s=wait,interruption_s=max(0,wall-net-wait),
        collection=collect,collection_bytes=span,eval_gpu_h=hours['formal'],
        episodes_per_h=7200000/wall,gpu_h_by_stage=dict(hours),total_gpu_h=sum(hours.values()),
        run_elapsed_s=max(e['unix'] for e in entries)-min(e['unix'] for e in entries),
        jobs_bytes=cutoff,job_span_s=elapsed,session_count=len(sessions),
        unmatched_gpu_jobs=[x for x,v in launched.items() if v['gpu'] is not None and x not in finished])

def detail(hist,proof):
    records=[]
    plans=[]
    paired=[]
    gaps=[]
    batches=[]
    peaks={}
    deployment=digest(D/'plans/deployment.json')
    for w in range(500):
        x=checked('formal',w)
        src=target('formal',w)
        assert digest(src)==proof['per_wave_sha256'][src.name]
        g=str(x['execution']['physical']['gpu'])
        peaks[g]=max(peaks.get(g,0),x['reserved_GiB'])
        for r in x['rows']:
            route=[]
            k=tuple(r[t] for t in identity[:3])
            for j,a in enumerate(r['call_trace']):
                nm=NAMES[PATHS.index(tuple(a['U']))]
                route.append(nm)
                u=a['proposal']
                assert 1<=u<=20 and a['accepted']==(a['gate']>0)
                assert nm==(NAMES[u] if a['accepted'] else 'P42')
                active=r['active_slots'][j]
                if r['slot']==min(active):
                    d=x['rows']
                    batches.append(dict(wave=w,replan=j,active_slots=' '.join(map(str,active)),
                        active=len(active),logical_calls=42*len(active),physical_calls=a['physical_calls'],
                        masks=' '.join(NAMES[PATHS.index(tuple(d[i]['call_trace'][j]['U']))] for i in active),
                        step1=' '.join(map(str,a['batch_slots'][0])),step2=' '.join(map(str,a['batch_slots'][1])),
                        batch_ms=r['batch_ms'][j],uuid=r['physical']['uuid']))
                plans.append(dict(suite=k[0],task_id=k[1],init_state=k[2],wave=w,slot=r['slot'],replan=j,U=nm,
                    proposal_id=u,proposal=NAMES[u],score=a['score'],gap=a['gap'],gate=a['gate'],accepted=a['accepted'],
                    last_depth=a['last_depth'],first_depth=len(a['steps_slots'][0]),
                    step1=' '.join(map(str,a['steps_slots'][0])),step2=' '.join(map(str,a['steps_slots'][1])),
                    logical_calls=42,physical_calls_B4=a['physical_calls'],active=len(active),
                    request_ms=r['request_ms'][j],batch_ms=r['batch_ms'][j],gpu_uuid=r['physical']['uuid'],
                    deployment_sha256=deployment,signature_sha256=r['signature_sha256'],
                    input_sha256=r['input_sha256'][j],plan_sha256=r['plan_sha256'][j]))
            z={name:r[name] for name in identity+['success','terminal','action_sha256','requests','steps','planning_s','episode_s','wall_s']}
            z.update(gpu_physical=g,uuid_physical=r['physical']['uuid'],source=str(src.relative_to(D)),
                switches=sum(a!=b for a,b in zip(route,route[1:])),full_last=route.count('P42'),
                route_sequence=' '.join(route),deployment_sha256=deployment)
            records.append(z)
            for name in BASE:
                old=hist[name].get(k)
                if old is None:continue
                wrong=[f for f in identity if old[f]!=r[f]]
                wrong.extend(f for f in ('input_sha256','proprio_sha256') if f in old and old[f]!=r[f][0])
                if wrong:
                    gaps.append(dict(baseline=name,suite=k[0],task=k[1],episode=k[2],fields=wrong))
                    continue
                paired.append(dict(baseline=name,**{f:r[f] for f in identity},success=r['success'],ref_success=old['success'],
                    episode_s=r['episode_s'],ref_episode_s=old['episode_s'],difference=int(r['success'])-int(old['success'])))
    assert len(records)==2000==len({(z['suite'],z['task_id'],z['episode']) for z in records})
    assert len(plans)==proof['requests'] and len(batches)==proof['batches']
    assert proof['physical_calls']==sum(v['physical_calls'] for v in batches)
    assert proof['logical_calls']==len(plans)*42==sum(v['logical_calls'] for v in batches)
    return records,plans,batches,paired,gaps,peaks

def aggregate(group):
    times=[r['episode_s'] for r in group]
    successful=[r['episode_s'] for r in group if r['success']]
    count=Counter(m for r in group for m in r['route_sequence'].split())
    n=len(group)
    total=sum(count.values())
    switches=sum(r['switches'] for r in group)
    steps=sum(r['steps'] for r in group)
    planning=sum(r['planning_s'] for r in group)
    return dict(n=n,success=len(successful),failures=n-len(successful),timeouts=sum(r['terminal']=='timeout' for r in group),
        mean_s=mean(times),p95_s=float(np.percentile(times,95)),success_mean_s=mean(successful),
        planning_s=planning,mean_planning_s=planning/n,requests=total,mean_requests=total/n,
        control_steps=steps,mean_control_steps=steps/n,full_last=count['P42'],split_last=total-count['P42'],
        split_fraction=(total-count['P42'])/total,switches=switches,adjacent=total-n,switch_rate=switches/max(1,total-n),
        distinct_masks=len(count),top_mask=max(NAMES,key=count.__getitem__),
        any_split_episodes=sum(r['full_last']<r['requests'] for r in group),
        switch_episodes=sum(r['switches']>0 for r in group),
        affected_tasks=len({(r['suite'],r['task_id']) for r in group if r['full_last']<r['requests']}),
        **{'mask_'+m:count[m]/total for m in NAMES})

def by_task(records,paired):
    index=read(D.parent/'R10F/checks/eval_tasks.json')
    assert index['status']=='PASS'
    instructions={(z['suite'],z['task']):z['language'] for z in index['tasks']}
    assert len(instructions)==40
    tasks=[]
    freq=[]
    for suite in SUITES:
        for tid in range(10):
            group=[z for z in records if (z['suite'],z['task_id'])==(suite,tid)]
            assert sorted(z['episode'] for z in group)==list(range(50))
            count=Counter(m for z in group for m in z['route_sequence'].split())
            for name in NAMES:
                freq.append(dict(suite=suite,task_id=tid,U=name,requests=count[name],fraction=count[name]/sum(count.values())))
            item=dict(suite=suite,task_id=tid,instruction=instructions[suite,tid],**aggregate(group))
            for name in BASE:
                ref=[v for v in paired if v['suite']==suite and v['task_id']==tid and v['baseline']==name]
                both=[v for v in ref if v['success'] and v['ref_success']]
                item.update({name+'_n':len(ref),name+'_success':sum(r['ref_success'] for r in ref),name+'_both':len(both),
                    name+'_R17_common_s':mean([z['episode_s'] for z in both]),
                    name+'_common_s':mean([z['ref_episode_s'] for z in both])})
            tasks.append(item)
    return tasks,freq

def dynamics(hist,records,stats):
    traces={'R17':[(z['suite'],z['task_id'],z['route_sequence'].split()) for z in records]}
    estimates={'R17':(stats['batches'],stats['physical_calls'],stats['resources']['eval_wall_s'])}
    if len(hist['R16'])==2000:
        reference=list(hist['R16'].values())
        traces['R16']=[(z['suite'],z['task_id'],z['masks']) for z in reference]
        counted=[v for z in reference for v in z['batch_calls'] if v]
        accepted=read(D.parent/'R16/checks/acceptance.json')
        assert sum(counted)==accepted['physical']
        elapsed=read(D.parent/'R16/checks/waves_audit.json')['elapsed_s']
        summary=D.parent/'R16/results/summary.json'
        if summary.is_file() and digest(summary)==accepted['files']['results/summary.json']:
            elapsed=read(summary)['resources']['eval_wall_s']
        estimates['R16']=(len(counted),sum(counted),elapsed)
    by_case={}
    rows=[]
    for method,seq in traces.items():
        calls,physical,elapsed=estimates[method]
        for suite in SUITES:
            for tid in range(10):
                path=[m for s,t,m in seq if s==suite and tid==t]
                assert len(path)==50
                count=Counter(m for ms in path for m in ms)
                n=sum(count.values())
                changed=sum(sum(a!=b for a,b in zip(m,m[1:])) for m in path)
                rows.append(dict(method=method,suite=suite,task_id=tid,requests=n,
                    any_split_episodes=sum(any(v!='P42' for v in m) for m in path),
                    switch_episodes=sum(len(set(m))>1 for m in path),switches=changed,
                    adjacent=n-50,split_fraction=(n-count['P42'])/n,
                    **{'count_'+m:count[m] for m in NAMES}))
        tasks=[r for r in rows if r['method']==method]
        count=Counter(m for s,t,ms in seq for m in ms)
        n=sum(count.values())
        sw=sum(t['switches'] for t in tasks)
        by_case[method]=dict(requests=n,batches=calls,logical_calls=n*42,physical_calls=physical,
            mean_calls=physical/calls,extra_calls=physical-42*calls,padding_fraction=1-n/(4*calls),
            full_last=count['P42']/n,split_last=(n-count['P42'])/n,switches=sw,adjacent=n-2000,
            switch_rate=sw/max(1,n-2000),affected_tasks=sum(t['any_split_episodes']>0 for t in tasks),
            any_split_episodes=sum(t['any_split_episodes'] for t in tasks),
            switch_episodes=sum(t['switch_episodes'] for t in tasks),
            varying_tasks=sum(sum(t['count_'+m]>0 for m in NAMES)>1 for t in tasks),
            wall_s=elapsed,episodes_per_h=7200000/elapsed,**{'mask_'+m:count[m]/n for m in NAMES})
    return by_case,rows

def table(path,rows,fields=None):
    buf=io.StringIO(newline='')
    out=csv.DictWriter(buf,fieldnames=fields or list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    return path,buf.getvalue().encode()

def build(prior=None):
    proof=read(D/'checks/waves_audit.json')
    assert proof['status']=='PASS' and proof['episodes']==2000 and not proof['violations'] and not proof['smoke']
    assert make('formal')==proof['signature']
    hist=histories()
    records,plans,batches,paired,gaps,peaks=detail(hist,proof)
    tasks,freq=by_task(records,paired)
    assert len(tasks)==40
    pairs=[]
    for name in BASE:
        group=[z for z in paired if z['baseline']==name]
        for scope in ('all','Long'):
            value=pair_summary(name,group,scope)
            if value:pairs.append(value)
    all_rows=aggregate(records)
    suites={s:aggregate([r for r in records if r['suite']==s]) for s in SUITES}
    counts=Counter(q['U'] for q in plans)
    proposed=Counter(q['proposal'] for q in plans)
    assert all(counts[m]==proof['mask_counts'][m] for m in NAMES)
    assert all(proposed[m]==proof['proposal_counts'][m] for m in NAMES[1:])
    assert all(proof[k]==all_rows[k] for k in ('requests','success','switches','full_last','split_last'))
    stats=dict(**all_rows,episodes=2000,suite_success={k:v['success'] for k,v in suites.items()},by_suite=suites,
        masks=proof['mask_counts'],proposal_counts=proof['proposal_counts'],batches=len(batches),
        physical_calls=proof['physical_calls'],logical_calls=proof['logical_calls'],padding=proof['padding'],
        peak_reserved_gib=peaks,steps=all_rows['control_steps'],violations=proof['violations'],pair_gaps=gaps,pairs=pairs,
        varying_tasks=sum(t['distinct_masks']>1 for t in tasks),smoke=False,signature=proof['signature'],
        resources=resources(proof,prior),deployment_sha256=digest(D/'plans/deployment.json'))
    dyn,changes=dynamics(hist,records,stats)
    stats['dynamic']=dyn
    dist=[dict(method=name,**entry) for name,entry in dyn.items()]
    suite_rows=[dict(suite=s,**row) for s,row in suites.items()]
    props=[dict(proposal=m,proposed=proposed[m],accepted=counts[m],rejected=proposed[m]-counts[m],
              frequency=proposed[m]/len(plans),accept_rate=counts[m]/proposed[m] if proposed[m] else None) for m in NAMES[1:]]
    output=dict(table(k+'.csv',v) for k,v in [('episodes',records),('requests',plans),('batches',batches),
        ('routes',freq),('per_task_time',tasks),('by_suite',suite_rows),('dynamics',dist),
        ('dynamic_tasks',changes),('eval_proposals',props)])
    output.update([table('paired.csv',pairs,['baseline','scope','n','W','L','net','pp','low95_pp','high95_pp','p_exact',
            'common_success','common_failure','episode_s','ref_episode_s']),
         table('pairs_by_episode.csv',paired,['baseline',*identity,'success','ref_success','episode_s','ref_episode_s','difference'])])
    return stats,output

def main(readonly=False):
    summary=OUT/'summary.json'
    prior=read(summary)['resources'] if summary.is_file() else None
    stats,files=build(prior)
    for name,content in files.items():
        if readonly:assert (OUT/name).read_bytes()==content
        else:atomic(OUT/name,content,raw=True)
    if readonly:assert read(summary)==stats
    else:atomic(summary,stats)
    print('R17 aggregate',stats['success'],stats['suite_success'],stats['requests'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--readonly',action='store_true')
    main(p.parse_args().readonly)
