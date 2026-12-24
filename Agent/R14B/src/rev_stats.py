"""Complete case reporting. Regenerate directly from waves with --verify."""
import argparse, csv, fcntl, io, os
from decimal import Decimal, localcontext
from scipy.stats import binomtest
from rev_raw import *
from rev_timing import enrich,source
import subprocess,sys
from concurrent.futures import ProcessPoolExecutor
LABELS=('Spatial','Object','Goal','Long')
TASK_ID={task:i for i,task in enumerate(TASKS)}
SCOPES={'all':list(range(40)),**{name:list(range(10*j,10*j+10)) for j,name in enumerate(LABELS)},
        'Long2468':[32,34,36,38],**{f'{LABELS[i//10]}_{i%10}':[i] for i in range(40)}}


def unit(x):
    return (*identity(x),x['initial_state_sha256'])


def align(data):
    # Check both directions with complete support; never form a reduced intersection.
    matched={}
    comparison_keys=None
    first={}
    fresh={}
    proprio={}
    for case,d in data.items():
        raw=d['rows']
        by={unit(x):x for x in raw}
        assert len(by)==len(raw)==2000 and {k[:3] for k in by}==ALL
        if comparison_keys is None:
            comparison_keys=sorted(by,key=lambda k:(TASK_ID[k[:2]],k[2]))
        assert set(by)==set(comparison_keys),case
        aligned=[]
        for key in comparison_keys:
            x=by[key]
            fp=tuple(x[k] for k in ('first_frame_sha256','wave','slot','noise_sha256','protocol_sha256',
                                     'topology_sha256','model_sha256','env_seed'))
            assert first.setdefault(key,fp)==fp,(case,key)
            if case!=HISTORY:
                assert fresh.setdefault(key,x['input0_sha256'])==x['input0_sha256'],(case,key)
            if case not in REUSED:
                h=x['proprio0_sha256']
                assert h!='NA' and proprio.setdefault(key,h)==h,(case,key)
                assert canonical([x['first_frame_sha256'],h,LANG[key[:2]],0,0.])==fresh[key]
            aligned.append(x)
        matched[case]=aligned
    for case,aligned in matched.items():
        for x in aligned:
            key=unit(x)
            x['verified_proprio0_sha256']=proprio.get(key,'NA')
            x['proprio_evidence']='stabilized state + RGB via R14A' if case==HISTORY else 'combined input digest via R14A' if case in REUSED else 'direct + combined input digest'
    return matched


def mean(v):
    return math.fsum(v)/len(v) if len(v) else 'NA'


def moments(v,prefix):
    q=np.percentile(v,[50,95])
    return {f'{prefix}_mean_ms':mean(v),f'{prefix}_p50_ms':float(q[0]),f'{prefix}_p95_ms':float(q[1])}


def eval_times(rows):
    episodes=[x['episode_s'] for x in rows]
    planned=[x['planning_s'] for x in rows]
    success=[x['episode_s'] for x in rows if x['success']]
    p50,p95=np.percentile(episodes,[50,95])
    requests=sum(x['requests'] for x in rows)
    plan50,plan95=np.percentile(planned,[50,95])
    return dict(episodes=len(rows),success=len(success),success_pct=100*len(success)/len(rows),
                success_n=len(success),failure=len(rows)-len(success),timeouts=sum(x['terminal']=='timeout' for x in rows),
                planning_p50_s=float(plan50),planning_p95_s=float(plan95),control_steps_mean=mean([x['steps'] for x in rows]),
                episode_mean_s=mean(episodes),episode_p50_s=float(p50),episode_p95_s=float(p95),
                success_episode_mean_s=mean(success),planning_mean_s=mean(planned),
                request_mean_ms=math.fsum(planned)*1000/requests,requests=requests,
                requests_per_episode=requests/len(rows),control_steps=sum(x['steps'] for x in rows))


def describe(case,d,rows,tables):
    plan=d['design']
    info=eval_times(rows)
    counts=collections.Counter()
    for scope,ids in SCOPES.items():
        if len(ids)==1 and scope not in ('Long_2','Long_4','Long_6','Long_8'):continue
        section=[rows[i] for j in ids for i in range(50*j,50*j+50)]
        tables['scope_times'].append(dict(case=case,scope=scope,source=source(case),**eval_times(section)))
    for i,(suite,task) in enumerate(TASKS):
        q=rows[i*50:i*50+50]
        assert [x['episode'] for x in q]==list(range(50))
        assert all(identity(x)[:2]==(suite,task) for x in q)
        stats=eval_times(q)
        tables['per_task_time'].append(dict(case=case,suite=suite,task_id=task,language=LANG[suite,task],task_name=LANG[suite,task],source=source(case),**stats))
        counts[LABELS[i//10]]+=stats['success']
        if i in SCOPES['Long2468']: counts['Long2468']+=stats['success']
    count={k:counts[k] for k in LABELS+('Long2468',)}
    elapsed=d['full_elapsed_s']
    net=d['net_execution_s']
    slots=4*len(d['batch_ms'])
    assert info['requests']==len(d['request_ms'])==len(d['queue_ms'])<=slots
    assert math.isclose(mean(d['request_ms']),info['request_mean_ms'],rel_tol=1.e-12)
    tables['summary'].append(dict(case=case,route=plan['route'],model='F5',N=plan['N'],
           calls='+'.join(map(str,map(len,plan['steps_slots']))),action_blocks=plan['action_blocks'],
           reused=case in REUSED,source=source(case),gpu_active_s=d['gpu_active_s'],gpu_count=len(d['devices_total']),
           active_workers_s=d['active_workers_s'],util_mean_pct=d['util_mean_pct'],util_samples=d['util_samples'],
           activity_fraction=d['gpu_active_s']/elapsed/len(d['devices_total']),manager_net_s=d['manager_net_s'],
           manager_full_s=d['manager_full_s'],peak_reserved_GiB=max(w['reserved_GiB'] for w in d['devices']),**info,**count,net_execution_s=net,full_elapsed_s=elapsed,
           wait_s=d['wait_s'],interruptions_s=max(0.,elapsed-net),episodes_per_hour=7200000/net,full_episodes_per_hour=7200000/elapsed,
           batches=slots//4,padding_slots=slots-info['requests'],padding_fraction=1-info['requests']/slots,
           **moments(d['batch_ms'],'batch'),**moments(d['queue_ms'],'queue_ipc'),
           **moments(d['barrier_ms'],'barrier_wait'),request_p50_ms=float(np.percentile(d['request_ms'],50)),request_p95_ms=float(np.percentile(d['request_ms'],95)),
           peak_GiB=max(w['peak_GiB'] for w in d['devices'])))
    tables['index'].extend(rows)
    tables['wave_devices'].extend(d['devices'])
    tables['gpu_time'].extend(d['devices_total'])


def exact_p(w,l):
    # Integer recursion preserves the exact tail even when a binary64 CDF underflows.
    n=w+l
    coeff=tail=1
    for k in range(min(w,l)):
        coeff=coeff*(n-k)//(k+1)
        tail+=coeff
    with localcontext() as ctx:
        ctx.prec=22
        p=min(Decimal(1),Decimal(2*tail)/Decimal(1<<n))
    if n and p>Decimal('1e-300'):
        assert math.isclose(float(p),binomtest(w,n).pvalue,rel_tol=1.e-10)
    return p


def contrasts(matched,tables):
    # One PCG64 stream independent of policy noise. Sample whole pairs inside fixed tasks.
    specs=CFG['contrasts_ordered']
    active=[(j,a,b) for j,(a,b) in enumerate(specs) if a in matched and b in matched]
    if not active: return
    rng=np.random.Generator(np.random.PCG64(CFG['bootstrap']['seed']))
    boot=CFG['bootstrap']['draws']
    outcomes={case:np.array([x['success'] for x in rows],dtype=np.int16).reshape(40,50) for case,rows in matched.items()}
    totals={case:np.empty((40,boot),dtype=np.int16) for case in matched}
    for task in range(40):
        draw=rng.integers(0,50,(boot,50))
        for case,values in outcomes.items(): totals[case][task]=values[task][draw].sum(axis=1)
    for order,a,b in active:
        diff=outcomes[a]-outcomes[b]
        boot_diff=totals[a]-totals[b]
        both=(outcomes[a]&outcomes[b]).ravel().astype(bool)
        for scope,ids in SCOPES.items():
            n=len(ids)*50
            left=int(outcomes[a][ids].sum())
            right=int(outcomes[b][ids].sum())
            W=int((diff[ids]>0).sum())
            L=int((diff[ids]<0).sum())
            assert W-L==left-right
            p=exact_p(W,L)
            ci=np.percentile(boot_diff[ids].sum(axis=0)*100/n,[2.5,97.5])
            key=dict(comparison=a+'-'+b,left=a,right=b,scope=scope,n=n)
            role='primary' if order==0 and scope=='all' else 'exploratory'
            tables['paired'].append(dict(**key,left_success=left,right_success=right,W=W,L=L,net=W-L,common_success=left-W,common_failure=n-left-L,
                   delta_pp=100*(W-L)/n,mcnemar_p=p,ci_low_pp=float(ci[0]),ci_high_pp=float(ci[1]),role=role))
            shared=[i for j in ids for i in range(j*50,j*50+50) if both[i]]
            all_idx=[i for j in ids for i in range(j*50,j*50+50)]
            pair_time=dict(**key,common_success=len(shared))
            for prefix,subset in (('all',all_idx),('common',shared)):
                for col in ('episode_s','planning_s','requests'):
                    x=[matched[a][i][col] for i in subset]
                    y=[matched[b][i][col] for i in subset]
                    tag=prefix+'_'+col.split('_')[0]
                    suffix='_s' if col.endswith('_s') else ''
                    pair_time.update({tag+'_left'+suffix:mean(x),tag+'_right'+suffix:mean(y),
                                      tag+'_delta'+suffix:mean([l-r for l,r in zip(x,y,strict=True)])})
            tables['paired_time'].append(pair_time)


def table(path,rows,empty):
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,list(rows[0]) if rows else empty)
    writer.writeheader()
    writer.writerows(rows)
    b=buf.getvalue().encode()
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as fp:
        fp.write(b)
        fp.flush()
        os.fsync(fp.fileno())
    assert tmp.read_bytes()==b
    os.replace(tmp,path)
    return digest(path)


def reconstruct(c):
    if c in REUSED:
        subprocess.run([sys.executable,str(OUT/'src/rev_archive.py'),c],check=True)
    return enrich(c,audit_case(c,True),True)


def build(fresh=False):
    cases=finished()
    if not cases:
        print('No accepted complete cases')
        return
    if fresh and any(c in REUSED for c in cases):
        subprocess.run([sys.executable,str(OUT/'src/rev_history.py')],check=True)
    if fresh:
        with ProcessPoolExecutor(max_workers=min(3,len(cases))) as pool:
            raw=dict(zip(cases,pool.map(reconstruct,cases),strict=True))
    else:
        raw={c:enrich(c,audit_case(c)) for c in cases}
    matched=align(raw)
    tables={s:[] for s in ('summary','per_task_time','paired','paired_time','index','wave_devices','gpu_time','scope_times')}
    for c,d in raw.items(): describe(c,d,matched[c],tables)
    contrasts(matched,tables)
    perf={(r['case'],r['suite'],r['task_id']):r for r in tables['per_task_time']}
    for field in ('episode_mean_s','planning_mean_s','success_pct'):
        tables['task_'+field]=[dict(suite=s,task_id=i,task_name=LANG[s,i],
             **{c:perf[c,s,i][field] if c in cases else 'NA' for c in CASES}) for s,i in TASKS]
    from rev_verify import verify
    checked=verify(tables,raw)
    from rev_sessions import failure_index
    tables['infrastructure']=failure_index(cases)
    checked['rows']['infrastructure']=len(tables['infrastructure'])
    sha={name:table(RES/f'{name}.csv',rows,['case','stage','wave','category','resolution'] if name=='infrastructure' else ['comparison','scope','n']) for name,rows in tables.items()}
    result=dict(status='PASS',cases=cases,primary='S36-P36',comparison_sha256=digest(DESIGN),
                bootstrap=CFG['bootstrap'],sources={c:digest(CHECK/f'rev_raw_{c}.json') for c in cases},
                verified=checked,complete=len(cases)==len(CASES),tables=sha,code={k:digest(OUT/'src'/k) for k in ('rev_stats.py','rev_raw.py','rev_verify.py','rev_sessions.py','rev_history.py','rev_timing.py','rev_archive.py','rev_replay.py')})
    save(CHECK/'rev_stats.json',result)
    print('PASS',cases,checked,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true',help='bypass signed caches and reconstruct all raw episodes')
    args=ap.parse_args()
    with (OUT/'runtime/review.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        build(args.verify)
