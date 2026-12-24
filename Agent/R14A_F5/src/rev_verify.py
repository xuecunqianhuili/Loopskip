"""Second computation of every contrast via integer binomial tails and bootstrap multiplicities."""
from collections import Counter
from fractions import Fraction
from decimal import Decimal
import math
import numpy as np
from rev_raw import CFG,TASKS,SUITES,ALL,identity,CHECK,HISTORY,read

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
            episode_mean_s=avg(elapsed),episode_p50_s=quantile(elapsed,.50),episode_p95_s=quantile(elapsed,.95),
            success_episode_mean_s=avg(wins),planning_mean_s=avg(planned),request_mean_ms=sum(planned)*1000/req,
            requests=req,requests_per_episode=req/len(rows),control_steps=sum(x['steps'] for x in rows))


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
    pairs=[(i,a,b) for i,(a,b) in enumerate(CFG['contrasts_ordered']) if a in raw and b in raw]
    assert len(tables['paired'])==len(tables['paired_time'])==46*len(pairs)
    checked=dict(complete_cases=cases,rows={name:len(v) for name,v in tables.items()},matched_pairs=2000*len(pairs))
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
                        'protocol_sha256','topology_sha256','model_sha256'):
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
            compare(r,n=n,left_success=common+W,right_success=common+L,W=W,L=L,net=W-L,delta_pp=(W-L)*100/n,
                    ci_low_pp=quantile(sample,.025)*100/n,ci_high_pp=quantile(sample,.975)*100/n)
            r=paired_time[a+'-'+b,scope]
            both=[k for k in ids if X[k]['success'] and Y[k]['success']]
            assert len(both)==common==r['common_success']
            for name in ('episode','planning'):
                lm=avg([X[k][name+'_s'] for k in both])
                rm=avg([Y[k][name+'_s'] for k in both])
                compare(r,**{name+'_left_s':lm,name+'_right_s':rm,name+'_delta_s':lm-rm if both else 'NA'})
    return checked
