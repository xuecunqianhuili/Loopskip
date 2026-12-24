"""Second computation of every contrast via integer binomial tails and bootstrap multiplicities."""
from collections import Counter
from fractions import Fraction
from decimal import Decimal
import math
import numpy as np
from rev_raw import A,digest,canonical,LANG,CFG,CASES,REUSED,TASKS,SUITES,ALL,identity,CHECK,HISTORY,read

NAMES=dict(zip(SUITES,['Spatial','Object','Goal','Long']))


def compare(record,**reference):
    for key,expected in reference.items():
        got=record[key]
        if isinstance(expected,(float,np.floating)):
            assert math.isclose(got,expected,rel_tol=1.e-10,abs_tol=0 if key=='mcnemar_p' else 1.e-11),(key,got,expected)
        else: assert got==expected,(key,got,expected)


def quantile(xs,p):
    ordered=sorted(xs)
    pos=(len(xs)-1)*p
    l,h=math.floor(pos),math.ceil(pos)
    return ordered[l]+(ordered[h]-ordered[l])*(pos-l)


def avg(seq):
    return sum(seq)/len(seq) if seq else 'NA'


def verify_clock(record,rows):
    elapsed=[x['episode_s'] for x in rows]
    planned=[x['planning_s'] for x in rows]
    wins=[x['episode_s'] for x in rows if x['terminal']=='success']
    req=sum((x['steps']+7)//8 for x in rows)
    compare(record,episodes=len(rows),success=len(wins),success_pct=len(wins)*100/len(rows),
            success_n=len(wins),failure=len(rows)-len(wins),timeouts=len(rows)-len(wins),
            planning_p50_s=quantile(planned,.50),planning_p95_s=quantile(planned,.95),
            control_steps_mean=avg([x['steps'] for x in rows]),episode_mean_s=avg(elapsed),episode_p50_s=quantile(elapsed,.50),episode_p95_s=quantile(elapsed,.95),
            success_episode_mean_s=avg(wins),planning_mean_s=avg(planned),request_mean_ms=sum(planned)*1000/req,
            requests=req,requests_per_episode=req/len(rows),control_steps=sum(x['steps'] for x in rows))


def verify_exposure(summary,devices):
    # Endpoint sweep independently recomputes wall time and active GPU exposure.
    events=sorted([(w['start_unix_ns'],w['uuid'],1) for w in devices]+[(w['end_unix_ns'],w['uuid'],-1) for w in devices])
    count=Counter()
    busy=net=0
    prev=events[0][0]
    for t,uid,sign in events:
        cards=sum(v>0 for v in count.values())
        busy+=cards*(t-prev)
        if cards: net+=t-prev
        prev=t
        count[uid]+=sign
    assert not any(count.values())
    wall=events[-1][0]-events[0][0]
    compare(summary,net_execution_s=net/1.e9,full_elapsed_s=wall/1.e9,gpu_active_s=busy/1.e9,
            gpu_count=len(count),activity_fraction=busy/wall/len(count),
            peak_reserved_GiB=max(x['reserved_GiB'] for x in devices))


def initial_evidence(raw):
    # The A audit checked equal stable states and RGB hashes for F150/F36/L30;
    # only the last two have the combined input hash. Recompute from B proprio.
    accepted=read(A/'checks/acceptance.json')
    receipt=read(A/'checks/rev_stats.json')
    assert accepted['status']==receipt['status']=='PASS' and accepted['score']==digest(A/'checks/rev_stats.json')
    assert set(REUSED)<=set(receipt['cases'])
    catalog={}
    for c,d in raw.items():
        if c in REUSED:
            file=A/f'checks/rev_raw_{c}.json'
            assert receipt['sources'][c]==digest(file)
            assert read(file)['cache_sha256']==read(CHECK/f'rev_archive_{c}.json')['cache_sha256']
        for r in d['rows']:
            key=identity(r)
            fp=(r['initial_state_sha256'],r['first_frame_sha256'],r['slot'],r['wave'])
            assert catalog.setdefault(key,fp)==fp
            h=r['proprio0_sha256']
            if c not in REUSED: assert h!='NA' and h==r['verified_proprio0_sha256']
            if c!=HISTORY and r['verified_proprio0_sha256']!='NA':
                assert r['input0_sha256']==canonical([r['first_frame_sha256'],r['verified_proprio0_sha256'],LANG[key[:2]],0,0.])
    if set(raw)-set(REUSED) and HISTORY in raw:
        # F150 supports stable-state equivalence only. Never label its first proprio as directly observed.
        assert all(r['proprio0_sha256']=='NA' for r in raw[HISTORY]['rows'])
    return dict(archive_acceptance=digest(A/'checks/acceptance.json'),archive_score=accepted['score'],
                direct_proprio_cases=[c for c in raw if c not in REUSED],combined_only_cases=[c for c in ('F36','L30') if c in raw],
                stable_state_RGB_only=[c for c in raw if c==HISTORY],aligned_keys=len(catalog),key_fingerprints=canonical(sorted(catalog.items())))


def verify(tables,raw):
    cases=list(raw)
    all_rows={}
    assert len(tables['summary'])==len(cases)
    assert len(tables['per_task_time'])==40*len(cases)
    assert len(tables['wave_devices'])==500*len(cases)
    assert len(tables['index'])==2000*len(cases)
    sums={}
    tasks={(r['case'],r['suite'],r['task_id']):r for r in tables['per_task_time']}
    for summary in tables['summary']:
        case=summary['case']
        d=raw[case]
        episodes={identity(x):x for x in d['rows']}
        assert set(episodes)==ALL
        all_rows[case]=episodes
        verify_clock(summary,d['rows'])
        bins=Counter(NAMES[k[0]] for k,x in episodes.items() if x['success'])
        longset=sum(x['success'] for k,x in episodes.items() if k[0]=='libero_10' and k[1] in (2,4,6,8))
        compare(summary,**{n:bins[n] for n in NAMES.values()},Long2468=longset)
        if case==HISTORY:
            prior=read(CHECK/'rev_history.json')
            compare(summary,success=prior['success'],Long=prior['long_success'])
        for s,i in TASKS:
            verify_clock(tasks[case,s,i],[episodes[s,i,j] for j in range(50)])
        batch=sum(x['batches'] for x in d['devices'])
        req=sum(x['requests'] for x in d['devices'])
        compare(summary,batches=batch,requests=req,padding_slots=batch*4-req,padding_fraction=(4*batch-req)/(4*batch),
                full_episodes_per_hour=2000/(d['full_elapsed_s']/3600),
                episodes_per_hour=2000/(d['net_execution_s']/3600),peak_GiB=max(x['peak_GiB'] for x in d['devices']))
        for name,field in [('batch','batch_ms'),('request','request_ms'),('queue_ipc','queue_ms'),('barrier_wait','barrier_ms')]:
            v=d[field]
            compare(summary,**{name+'_mean_ms':avg(v),name+'_p50_ms':quantile(v,.5),name+'_p95_ms':quantile(v,.95)})
        verify_exposure(summary,d['devices'])
    assert len(tables['scope_times'])==10*len(cases)
    for line in tables['scope_times']:
        rows=all_rows[line['case']]
        scope=line['scope']
        selected=[]
        for (s,t,i),r in rows.items():
            if scope in ('all',NAMES[s],f'{NAMES[s]}_{t}') or (scope=='Long2468' and s==SUITES[3] and t in (2,4,6,8)):
                selected.append(r)
        verify_clock(line,selected)
    for field in ('episode_mean_s','planning_mean_s','success_pct'):
        wide=tables['task_'+field]
        assert [(r['suite'],r['task_id']) for r in wide]==list(TASKS)
        for row in wide:
            for c in CASES:
                assert row[c]==(tasks[c,row['suite'],row['task_id']][field] if c in cases else 'NA')
    pairs=[(i,a,b) for i,(a,b) in enumerate(CFG['contrasts_ordered']) if a in raw and b in raw]
    assert len(tables['paired'])==len(tables['paired_time'])==46*len(pairs)
    checked=dict(initial_evidence=initial_evidence(raw),complete_cases=cases,rows={name:len(v) for name,v in tables.items()},matched_pairs=2000*len(pairs))
    if not pairs: return checked
    paired={(r['comparison'],r['scope']):r for r in tables['paired']}
    paired_time={(r['comparison'],r['scope']):r for r in tables['paired_time']}
    seed=CFG['bootstrap']['seed']
    draws=CFG['bootstrap']['draws']
    rng=np.random.default_rng(seed)
    for task in TASKS:
        # Each row is the multiplicity of every state drawn in that task; use one matrix per task.
        count=np.bincount((rng.integers(0,50,(draws,50))+50*np.arange(draws)[:,None]).ravel(),
                          minlength=draws*50).reshape(draws,50).astype(np.int16)
        for case,ep in all_rows.items():
            values=np.asarray([ep[(*task,j)]['terminal']=='success' for j in range(50)],dtype=np.int16)
            sums[task,case]=count@values
    scopes={'all':TASKS,'Long2468':[(SUITES[3],j) for j in range(2,9,2)]}
    for task in TASKS:
        name=NAMES[task[0]]
        scopes.setdefault(name,[]).append(task)
        scopes[f'{name}_{task[1]}']=[task]
    for order,a,b in pairs:
        X,Y=all_rows[a],all_rows[b]
        for k in ALL:
            for col in ('initial_state_sha256','first_frame_sha256','noise_sha256','env_seed','wave','slot',
                        'protocol_sha256','topology_sha256','model_sha256','verified_proprio0_sha256'):
                assert X[k][col]==Y[k][col],(a,b,k,col)
        for scope,selected in scopes.items():
            ids=sorted(k for k in ALL if k[:2] in selected)
            n=len(ids)
            assert n==50*len(selected)
            totals=Counter((X[k]['success'],Y[k]['success']) for k in ids)
            W,L=totals[1,0],totals[0,1]
            common=totals[1,1]
            tail=sum(math.comb(W+L,i) for i in range(min(W,L)+1))
            rational=min(Fraction(1),Fraction(2*tail,2**(W+L)))
            p=Decimal(rational.numerator)/Decimal(rational.denominator)
            sample=sum(sums[t,a]-sums[t,b] for t in selected)
            r=paired[a+'-'+b,scope]
            assert (r['role']=='primary')==(order==0 and scope=='all')
            assert abs(r['mcnemar_p']-p)<Decimal('1e-20')*p
            compare(r,n=n,common_success=common,common_failure=totals[0,0],left_success=common+W,right_success=common+L,W=W,L=L,net=W-L,delta_pp=(W-L)*100/n,
                    ci_low_pp=quantile(sample,.025)*100/n,ci_high_pp=quantile(sample,.975)*100/n)
            r=paired_time[a+'-'+b,scope]
            both=[k for k in ids if X[k]['success'] and Y[k]['success']]
            assert len(both)==common==r['common_success']
            for scope_tag,subset in [('all',ids),('common',both)]:
                for name in ('episode','planning','requests'):
                    unit='' if name=='requests' else '_s'
                    lm=avg([X[k][name+unit] for k in subset])
                    rm=avg([Y[k][name+unit] for k in subset])
                    prefix=scope_tag+'_'+name
                    compare(r,**{prefix+'_left'+unit:lm,prefix+'_right'+unit:rm,prefix+'_delta'+unit:lm-rm if subset else 'NA'})
    return checked
