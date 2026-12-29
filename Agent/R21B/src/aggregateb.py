"""Reconstruct every score, tier, active B4 union, terminal and paired comparison from wave files."""
from collections import Counter, defaultdict
import argparse
import csv
import io
import math

import numpy as np

from evalb import CASES, checked, target, signature, audit_repeat
from histb import EXPECTED, IDENTITY, OFFICIAL, slim, audit as audit_history
from evalproto import D, P, SUITES, canonical, digest, read, atomic, key

OUT=D/'results'
TIERS=(39,42,45)
REFS=('R17','Shuffle','BS2-42','R21','F60')
LONG='libero_10'

def write(path,obj,readonly):
    if isinstance(obj,bytes):
        if readonly:assert path.read_bytes()==obj,path
        else:atomic(path,obj,raw=True)
    elif readonly:assert read(path)==obj,path
    else:atomic(path,obj)

def csvdata(rows,name):
    headers={'paired':'baseline scope n W L net pp low95_pp high95_pp p_exact common_success common_failure'.split(),
             'pairs_by_episode':['baseline',*IDENTITY,'adaptive_success','ref_success','difference']}
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]) if rows else headers[name],lineterminator='\n')
    w.writeheader(); w.writerows(rows)
    return buf.getvalue().encode()

def exact(w,l):
    # Binomial on discordant pairs, two equally extreme tails.
    return min(1.,(2*sum(math.comb(w+l,i) for i in range(min(w,l)+1)))/(1<<(w+l)))

def pair_summary(ref,rows,scope):
    group=[r for r in rows if scope=='all' or r['suite']==LONG]
    n=len(group)
    if n!=(2000 if scope=='all' else 500): return None
    tasks=defaultdict(list)
    for z in group:tasks[z['suite'],z['task_id']].append(z['difference'])
    assert all(len(v)==50 for v in tasks.values())
    rng=np.random.default_rng(42)
    net=np.zeros(20000,dtype='int64')
    w=l=0
    for _,d in sorted(tasks.items()):
        a,b=d.count(1),d.count(-1)
        w+=a; l+=b
        # Equivalent to resampling the 50 observed paired differences with replacement.
        counts=rng.multinomial(50,[a/50,b/50,(50-a-b)/50],size=len(net))
        net+=counts[:,0]-counts[:,1]
    lo,hi=np.percentile(net*100/n,[2.5,97.5])
    assert w-l==sum(z['adaptive_success'] for z in group)-sum(z['ref_success'] for z in group)
    both=sum(z['adaptive_success'] and z['ref_success'] for z in group)
    return dict(baseline=ref,scope=scope,n=n,W=w,L=l,net=w-l,pp=(w-l)*100/n,low95_pp=float(lo),
        high95_pp=float(hi),p_exact=exact(w,l),common_success=both,common_failure=n-w-l-both)

def join(records,hist):
    paired=[]; summary=[]; gaps=[]
    lookup={case:{key(r):r for r in rows} for case,rows in {**records,**hist}.items()}
    assert all(len(lookup[c])==len(v) for c,v in {**records,**hist}.items())
    for ref in REFS:
        group=[]
        for k,z in sorted(lookup['Adaptive'].items()):
            old=lookup[ref].get(k,{})
            wrong=['missing'] if not old else [f for f in IDENTITY if z[f]!=old[f]]
            if wrong:
                gaps.append(dict(baseline=ref,episode_key=list(k),fields=wrong));continue
            group.append(dict(baseline=ref,**{f:z[f] for f in IDENTITY},adaptive_success=z['success'],
                ref_success=old['success'],difference=int(z['success'])-int(old['success'])))
        paired.extend(group)
        for scope in ('all','Long'):
            p=pair_summary(ref,group,scope)
            if p is not None:summary.append(p)
    return paired,summary,gaps

def aggregate(group):
    n=len(group)
    nreq=sum(r['requests'] for r in group)
    counts=[sum(z['n'+str(b)] for z in group) for b in TIERS]
    assert sum(counts)==nreq>0
    logical=sum(r['logical_calls'] for r in group)
    assert logical==sum(b*f for b,f in zip(TIERS,counts))==42*nreq+3*(counts[2]-counts[0])
    mean=logical/nreq
    succeeded=sum(r['success'] for r in group)
    sw=sum(r['switches'] for r in group)
    steps=sum(r['steps'] for r in group)
    secs=[r['episode_s'] for r in group]
    planning=math.fsum(r['planning_s'] for r in group)
    return dict(n=n,success=succeeded,success_rate=succeeded/n,timeout=n-succeeded,
        requests=nreq,mean_requests=nreq/n,control_steps=steps,mean_steps=steps/n,
        planning_s=planning,mean_planning_s=planning/n,mean_episode_s=math.fsum(secs)/n,
        p95_episode_s=float(np.percentile(secs,95)),wall_with_reset_s=math.fsum(r['wall_s'] for r in group)/n,
        logical_calls=logical,mean_cost=mean,mean_episode_calls=logical/n,
        switches=sw,adjacent=nreq-n,switch_rate=sw/max(1,nreq-n),switch_episodes=sum(r['switches']>0 for r in group),
        distinct_tiers=sum(f>0 for f in counts),
        **{'n'+str(b):f for b,f in zip(TIERS,counts)},**{'p'+str(b):f/nreq for b,f in zip(TIERS,counts)})

def collect(case):
    meta=signature(case)
    rows=[]; req=[]; batch=[]; hashes={}; peaks={}; wave_s=[]; gpu=Counter()
    for w in range(500):
        path=target('formal',case,w)
        x=checked('formal',case,w,meta)
        hashes[path.name]=digest(path)
        dev=x['execution']['physical']
        g=str(dev['gpu'])
        gpu[g]+=1
        peaks[g]=max(peaks.get(g,0.),x['reserved_GiB'])
        wave_s.append(x['wave_s'])
        for r in x['rows']:
            tiers=[]
            for j,a in enumerate(r['call_trace']):
                c=sum(map(len,a['steps_slots']))
                assert c==a['budget']
                tiers.append(c)
                live=r['active_slots'][j]
                if r['slot']==live[0]:
                    ts=[x['rows'][s]['call_trace'][j] for s in live]
                    batch.append(dict(case=case,wave=w,replan=j,active_slots=' '.join(map(str,live)),
                        active=len(live),logical_calls=sum(t['logical_calls'] for t in ts),physical_calls=a['physical_calls'],
                        tiers=' '.join(str(t['budget']) for t in ts),paths=' '.join(str(t['id']) for t in ts),
                        step1=' '.join(map(str,a['batch_slots'][0])),step2=' '.join(map(str,a['batch_slots'][1])),
                        batch_ms=r['batch_ms'][j],gpu_uuid=dev['uuid'],signature_sha256=meta['signature_sha256']))
                req.append(dict(case=case,suite=r['suite'],task_id=r['task_id'],episode=r['episode'],wave=w,slot=r['slot'],
                    replan=j,physical_step=j*8,U=''.join(map(str,a['U'])),proposal=a['proposal'],score=a['score'],gap=a['gap'],
                    g=a['gate'],accepted=a['accepted'],q39=a['q39'],q42=a['q42'],q45=a['q45'],eta=r['eta'],
                    adaptive=a['adaptive'],budget=c,path_id=a['id'],step1=' '.join(map(str,a['steps_slots'][0])),
                    step2=' '.join(map(str,a['steps_slots'][1])),logical_calls=c,physical_calls_B4=a['physical_calls'],
                    active_slots=' '.join(map(str,live)),request_ms=r['request_ms'][j],batch_ms=r['batch_ms'][j],
                    gpu_uuid=dev['uuid'],signature_sha256=meta['signature_sha256'],deployment_sha256=meta['deployment_sha256'],
                    input_sha256=r['input_sha256'][j],plan_sha256=r['plan_sha256'][j],noise_sha256=r['noise_sha256']))
            # histb.slim already supplies the episode tier fields. Verify them against
            # the executed original slots before appending run-specific provenance.
            episode=slim(r)
            assert len(tiers)==episode['requests'] and sum(tiers)==episode['logical_calls']
            assert episode['mean_cost']==sum(tiers)/len(tiers)
            assert all(episode[f'n{b}']==tiers.count(b) for b in TIERS)
            assert episode['switches']==sum(a!=b for a,b in zip(tiers,tiers[1:]))
            assert episode['tier_sequence']==' '.join(map(str,tiers))
            z=dict(case=case,**episode,source=str(path.relative_to(D)),gpu=g,gpu_uuid=dev['uuid'],
                wall_s=r['wall_s'],signature_sha256=meta['signature_sha256'],deployment_sha256=meta['deployment_sha256'])
            rows.append(z)
    assert len(rows)==2000 and {key(r) for r in rows}==OFFICIAL
    assert len(req)==len({(*key(r),r['replan']) for r in req})==sum(r['active'] for r in batch)
    assert len(batch)==len({(r['wave'],r['replan']) for r in batch})
    assert sum(r['logical_calls'] for r in req)==sum(r['logical_calls'] for r in batch)==sum(r['logical_calls'] for r in rows)
    assert {v.name for v in path.parent.glob('wave_*.json')}==set(hashes)
    phys=sum(b['physical_calls'] for b in batch)
    proof=dict(signature=meta,per_wave_sha256=hashes,episodes=len(rows),requests=len(req),batches=len(batch),
        physical_calls=phys,mean_batch_calls=phys/len(batch),slot_utilization=len(req)/(4*len(batch)),
        b4_service_s=math.fsum(b['batch_ms'] for b in batch)/1000,
        physical_histogram={str(k):v for k,v in sorted(Counter(r['physical_calls'] for r in batch).items())},
        active_histogram={str(k):v for k,v in sorted(Counter(r['active'] for r in batch).items())},
        waves_per_gpu=dict(gpu),peak_reserved_gib=peaks,wave_worker_h=math.fsum(wave_s)/3600)
    return rows,req,batch,proof

def match(a,b):
    diff=a['mean_cost']-b['mean_cost']
    pp=[100*(a[f'p{t}']-b[f'p{t}']) for t in TIERS]
    # Exact integer comparisons avoid changing threshold decisions at a floating-point boundary.
    n,m=a['requests'],b['requests']
    x,y=a['logical_calls']-42*n,b['logical_calls']-42*m
    a_ok,b_ok,pair_ok=10*abs(x)<=n,10*abs(y)<=m,10*abs(x*m-y*n)<=n*m
    props=all(50*abs(a[f'n{t}']*m-b[f'n{t}']*n)<=n*m for t in TIERS)
    return dict(delta_R17=x/n,shuffle_delta_R17=y/m,delta_Shuffle=diff,
        tier_delta_Shuffle_pp=pp,adaptive_R17_ok=a_ok,shuffle_R17_ok=b_ok,mean_diff_ok=pair_ok,
        tier_diff_ok=props,adaptive_shuffle_ok=a_ok and b_ok and pair_ok and props)

def build(readonly=False):
    if not __debug__:raise RuntimeError('Run the formal audit without Python optimization')
    deploy=read(D/'plans/deployment.json')
    run=read(D/'plans/run.json')
    assert deploy['signature']==canonical({k:v for k,v in deploy.items() if k!='signature'})
    assert run['signature']==canonical(run['spec']) and run['spec']['deployment']==deploy['signature']
    assert run['spec']['inference']=={case:signature(case,'formal') for case in CASES}
    repeat=audit_repeat(True)
    hist_proof=audit_history(True) if readonly else read(D/'checks/history.json')
    assert set(hist_proof)==set(EXPECTED)==set(REFS)-{'Shuffle'}
    histories={}
    for name in EXPECTED:
        path=D/'review'/(name+'.json')
        assert digest(path)==hist_proof[name]['rows_sha256']
        histories[name]=read(path)
    index=read(D.parent/'R10F/checks/eval_tasks.json')
    assert index['status']=='PASS' and digest(D.parent/'R10F/checks/eval_tasks.json')==P['tasks_sha256']
    tasks=[dict(suite=r['suite'],task_id=r['task'],instruction=r['language']) for r in index['tasks']]
    assert len(tasks)==40 and len({(t['suite'],t['task_id']) for t in tasks})==40
    records={}; proofs={}; summary={}; suites=[]; requests=[]; batches=[]
    for case in CASES:
        rows,req,batch,proof=collect(case)
        records[case]=rows
        proofs[case]=proof
        requests.extend(req);batches.extend(batch)
        suites.extend(dict(case=case,suite=s,**aggregate([z for z in rows if z['suite']==s])) for s in SUITES)
        varying=changed=0
        for t in tasks:
            part=[z for z in rows if key(z)[:2]==(t['suite'],t['task_id'])]
            assert sorted(z['episode'] for z in part)==list(range(50))
            stats=aggregate(part)
            varying+=stats['distinct_tiers']>1
            changed+=stats['switches']>0
            t.update({case+'_'+k:v for k,v in stats.items()})
            t[case+'_varies']=stats['distinct_tiers']>1
        stats=aggregate(rows)
        assert stats['requests']==proof['requests'] and stats['n']==proof['episodes']==2000
        assert proof['signature']==run['spec']['inference'][case]
        assert proof['signature']['deployment']==deploy['signature']
        assert proof['signature']['deployment_sha256']==canonical(deploy)
        for field,value in proof.items():
            if field not in ('signature','per_wave_sha256'):
                assert field not in stats or stats[field]==value
                stats[field]=value
        stats.update(long=sum(z['success'] for z in rows if z['suite']==LONG),
            long_n=sum(z['suite']==LONG for z in rows),varying_tasks=varying,switching_tasks=changed)
        assert stats['long_n']==500
        summary[case]=stats
        print(case,summary[case]['success'],summary[case]['long'],len(req),flush=True)
    paired,pairs,gaps=join(records,histories)
    match_stats=match(summary['Adaptive'],summary['Shuffle'])
    summary.update(history={k:{i:j for i,j in v.items() if i!='raw'} for k,v in hist_proof.items()},
        by_suite=suites,pairs=pairs,pair_gaps=gaps,budget_match=match_stats,deployment_sha256=digest(D/'plans/deployment.json'))
    all_rows=sum(records.values(),[])
    tables={'episodes':all_rows,'requests':requests,'batches':batches,'tasks':tasks,'by_suite':suites,
            'paired':pairs,'pairs_by_episode':paired}
    for name,rows in tables.items():
        write(OUT/(name+'.csv'),csvdata(rows,name),readonly)
    audit=dict(status='PASS',waves=1000,episodes=4000,excluded=repeat['excluded'],cases=proofs,
        outputs={k:digest(OUT/(k+'.csv')) for k in tables},repeat=digest(D/'checks/repeat.json'),
        history=digest(D/'checks/history.json'),pair_gaps=len(gaps))
    write(D/'checks/waves_audit.json',audit,readonly)
    write(OUT/'summary.json',summary,readonly)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--readonly',action='store_true')
    result=build(parser.parse_args().readonly)
    print('Formal summary verified',OUT/'summary.json','pair gaps',len(result['pair_gaps']),flush=True)
