"""R21 paired B1 benchmark using R18C measurement and R14C instrumentation. Raw files are committed by complete round, never by case."""
import argparse,copy,csv,fcntl,hashlib,io,os,time,traceback,types
from collections import Counter
import numpy as np
from paths21 import LOGICAL21
from evalproto import D,region,make,PATHS,LOGICAL,canonical,raw_sha,atomic,digest,read,now,occupancy,MAP,require,BASE14

CASES=('F60','P42','BS2-42','R17','Adaptive','Shuffle','Force39','Force42','Force45')
DYNAMIC=CASES[3:]
NEW=DYNAMIC[1:]
FORCED={name:int(name[-2:]) for name in NEW if name.startswith('Force')}
R17=D.parent/'R17'
INPUT_PLAN=D/'plans/b1.json'
MODEL_SHA='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
DEPLOY_SHA='a9c8df79dd8c4d0f9296de41c3217e32b20e9529daf7585f9e82ae3487318281'
assert D.name=='R21' and __debug__
clock=time.perf_counter_ns


def order(j):
    offset=(j//2)%len(CASES)
    cases=CASES[offset:]+CASES[:offset]
    return list(reversed(cases)) if j%2 else list(cases)


def locked_inputs(write=False):
    """Validate all 120 R14C observations using their original archive, then bind our balanced order."""
    import benchio
    manifest,examples=benchio.dataset()
    entries=[]
    for j,v in enumerate(manifest['b1']):
        assert v['round']==j
        entry={k:v[k] for k in ('wave','slot','suite','task_id','episode','input_sha256','first_frame','task')}
        entries.append(dict(round=j,order=order(j),**entry))
    assert len(entries)==120 and Counter(x['episode'] for x in entries)=={0:40,17:40,34:40}
    assert len(set((x['wave'],x['slot']) for x in entries))==120
    assert all(entries[j]['order']==entries[j-1]['order'][::-1] for j in range(1,120,2))
    assert all(set(Counter(x['order'][i] for x in entries).values()) <= {12,13,14} for i in range(9))
    assert len({(v['suite'],v['task_id'],v['episode']) for v in entries})==120
    assert digest(R17/'plans/deployment.json')==DEPLOY_SHA and digest(R17/'weights/router.pt')==MODEL_SHA
    old=read(D.parent/'R18C/plans/b1.json')['spec']['inputs']
    assert [{k:v for k,v in r.items() if k!='order'} for r in entries]==[{k:v for k,v in r.items() if k!='order'} for r in old]
    spec=dict(inputs=entries,model=manifest['model_sha256'],noise=manifest['noise_sha256'],
              r17_deployment=DEPLOY_SHA,r17_router=MODEL_SHA,cases=list(CASES),warmup=20,rounds=120,
              phases=['plain','replay'],bootstrap=20000,seed=42,manifest_sha256=canonical(manifest),
              source='../R14C/checks/bench/observations.json',observations=digest(BASE14/'checks/bench/observations.json'))
    lock=dict(spec=spec,signature=canonical(spec))
    if write:atomic(INPUT_PLAN,lock)
    assert read(INPUT_PLAN)==lock
    return manifest,examples


def protocol(stage):
    assert stage=='formal'
    release=read(D/'plans/deployment.json')
    assert release['router_sha256']==digest(D/'weights/router.pt')
    assert read(D/'checks/reload.json')['signature']==release['signature']
    assert release['parent_sha256']==MODEL_SHA
    code=['src/dynamic21.py','src/budget21.py','src/paths21.py','src/check21.py','src/evalproto.py','env.sh']
    assert all(digest(D/k)==release['source'][k] for k in code)
    return dict(deployment=make(stage),source=digest(__file__),eta=release['eta'],counts=release['counts'],
        model=release['router_sha256'],files={k:digest(D/k) for k in code+['plans/deployment.json','weights/router.json']},
        shuffle='first plan, episode deck built before timing, draw looked up inside request',
        original={f:digest(R17/f) for f in ('src/dynamic17.py','plans/deployment.json','weights/router.pt')},
        lock_sha256=digest(INPUT_PLAN),
        timing=[digest(BASE14/'src'/k) for k in ('benchio.py','benchprofile.py')],
        inputs=digest(BASE14/'checks/bench/observations.json'),warmup=20,rounds=120,
        cases=list(CASES),order='rotate every pair, alternating forward/reverse',
        wall='synchronized input views, text, noise through CPU actions and final synchronization',
        interval='paired bootstrap entire nine-policy rounds, mean difference and ratio of means',
        extra='target minus reference in ms',ratio='mean of reference divided by mean of target',
        seed=42,bootstrap=20000,replay='Separate profiles. Host wait and stream overlap. Missing core rounds count as 0. '
        'host_sync_ms includes path host wait, return-to-CPU block and final sync. '
        'budget_ms is a subset of route_ms, stream timing excludes the host-only Shuffle lookup.')


def distribution(values):
    x=np.asarray(values,dtype=np.float64)
    assert x.ndim==1 and len(x)>0 and np.isfinite(x).all()
    return dict(n=len(x),mean_ms=float(x.mean()),p50_ms=float(np.percentile(x,50)),p95_ms=float(np.percentile(x,95)))


def key(row):
    return '/'.join(str(row[k]) for k in ('suite','task_id','episode'))


def first_draw(row,counts):
    # Independent implementation of deck(seed=21042, episode)[0].
    import json
    payload=json.dumps([21042,key(row)],separators=(',',':')).encode()
    gen=np.random.Generator(np.random.PCG64(int(hashlib.sha256(payload).hexdigest(),16)))
    return int(gen.permutation(np.repeat([39,42,45],counts))[0])


def check_samples(samples,phase,j):
    plan=read(D/'plans/deployment.json')
    row=read(INPUT_PLAN)['spec']['inputs'][j]
    assert [v['case'] for v in samples]==order(j)==row['order']
    assert len({tuple(s['args_sha256']) for s in samples})==1
    bycase={v['case']:v for v in samples}
    r17=bycase['R17']
    proposal=r17['routing']['proposal']
    assert 1<=proposal<=20
    gate=r17['routing']['gate']
    assert np.isfinite([gate,r17['routing']['gap'],r17['routing']['score']]).all()
    assert r17['routing']['gap']>=0
    standard=proposal if gate>0 else 0
    f,m,s=bycase['Adaptive']['q']
    assert np.isfinite([f,m,s]).all() and m==max(0.,gate)
    eta=np.float32(plan['eta'])
    adaptive=[42,39,45][np.argmax([m,np.float32(f)+eta,np.float32(s)-eta])]
    budgets=dict(R17=42,Adaptive=adaptive,Shuffle=first_draw(row,plan['counts']),**FORCED)
    prev=0
    for v in samples:
        assert prev<=v['start_ns']<v['end_ns'] and v['ms']==(v['end_ns']-v['start_ns'])*1e-6
        prev=v['end_ns']
        k=v['case']
        assert v['calls']==sum(map(len,v['slots']))
        assert ('cpu_ns' in v)==('cuda_ms' in v)==(phase=='replay')
        if k in DYNAMIC:
            assert v['routing']==r17['routing'] and v['U']==list(PATHS[proposal])
            assert all(v['hashes'][m]==r17['hashes'][m] for m in ('features','scores','hidden'))
            if k in NEW:
                assert v['q']==bycase['Adaptive']['q'] and v['adaptive']==adaptive
            assert v['calls']==budgets[k]
            expected={39:proposal+20,42:standard,45:proposal+40}[v['calls']]
            assert v['path_id']==expected and v['slots']==LOGICAL21[expected]
            ref=bycase['Force'+str(v['calls'])]
            assert v['hashes']==ref['hashes']
            if expected<=1:
                static=bycase[('P42','BS2-42')[expected]]
                for what in ('command','physical','normalized'):
                    assert v['hashes'][what]==static['hashes'][what]
            if phase=='replay':
                assert v['velocities']==ref['velocities'] and v['states']==ref['states']
        elif k in ('BS2-42','P42'):
            assert v['path_id']==int(k=='BS2-42') and LOGICAL[v['path_id']]==v['slots']
        else:
            assert k=='F60' and v['path_id']==k and v['slots']==[list(range(30))]*2


def read_round(path,signature,phase,j,uuid):
    d=read(path)
    r=d['record']
    assert canonical(r)==d['sha256']
    assert r['signature']==signature and r['phase']==phase and r['j']==j and r['uuid']==uuid
    assert r['load']['visible']==uuid
    check_samples(r['samples'],phase,j)
    return r


def line_for(sample):
    line={}
    for name,x,y in sample['cpu_ns']:
        assert sample['start_ns']<=x<=y<=sample['end_ns'] and ('host',name) not in line
        line['host',name]=(y-x)*1e-6
    previous=0.
    for name,t in sample['cuda_ms']:
        assert previous<=t and ('stream',name) not in line,(sample['case'],name,previous,t)
        line['stream',name]=t-previous
        previous=t
    assert all(('stream',name) in line for name in ('vae','1.update','2.update','return_cpu'))
    k=sample['case']
    if k in DYNAMIC:
        names=['pool','normalize','selector','gate','path_copy','dispatch']
        if k in NEW:names.append('budget')
        assert all(('stream',name) in line for name in names)
        assert ('host','path_host_wait') in line
        line['aggregate','route_ms']=sum(line['stream',name] for name in names)
    for jstep in range(1,1+len(sample['slots'])):
        line['aggregate',f'action_step_{jstep}']=sum(t for (source,name),t in line.items()
                                                    if source=='stream' and name.startswith(str(jstep)+'.'))
        for rnd in (1,2,3,4):
            line.setdefault(('stream',f'{jstep}.core{rnd}'),0.)
    assert len(sample['states'])==len(sample['velocities'])==2
    assert sample['states'][-1]==sample['hashes']['normalized']
    line['aggregate','budget_ms']=line.get(('stream','budget'),0.)
    line['aggregate','vision_ms']=sum(line['stream',name] for name in
           ('vae','state_minmax','proprio','vision_prepare','attention_mask','vision_prefill'))
    line['aggregate','action_ms']=sum(line['aggregate',f'action_step_{i}'] for i in (1,2))+sum(
           line['stream',name] for name in ('scheduler','action_context','inverse_minmax'))
    line['aggregate','host_sync_ms']=line.get(('host','path_host_wait'),0.)+line['host','return_cpu']+line['host','final_sync']
    return line


def csv_bytes(table):
    f=io.StringIO(newline='')
    wr=csv.DictWriter(f,list(table[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(table)
    return f.getvalue().encode()


def ci(values):
    return np.quantile(values,[.025,.975]).tolist()


def intervals(samples,proto):
    n=proto['rounds']
    pick=np.random.default_rng(proto['seed']).integers(n,size=(proto['bootstrap'],n))
    boot={k:np.asarray(v)[pick].mean(1) for k,v in samples.items()}
    cases={k:dict(**distribution(v),mean_ci95_ms=ci(boot[k])) for k,v in samples.items()}
    pairs=[]
    extra={k:{} for k in CASES}
    for target in CASES:
        for base in CASES:
            if base==target:continue
            diff=np.asarray(samples[target])-np.asarray(samples[base])
            ratio=cases[base]['mean_ms']/cases[target]['mean_ms']
            d=ci(boot[target]-boot[base])
            r=ci(boot[base]/boot[target])
            info=dict(**distribution(diff),mean_ci95_ms=d,ratio=ratio,ratio_ci95=r)
            frac=ci(100*(1-boot[target]/boot[base]))
            extra[target][base]=dict(**info,paired_ms=diff.tolist(),saving_pct=100*(1-1/ratio),saving_ci95_pct=frac)
            pairs.append(dict(baseline=base,target=target,n=n,baseline_ms=cases[base]['mean_ms'],
                target_ms=cases[target]['mean_ms'],target_minus_baseline_ms=info['mean_ms'],lower_ms=d[0],
                upper_ms=d[1],median_extra_ms=info['p50_ms'],baseline_over_target=ratio,
                ratio_lower=r[0],ratio_upper=r[1],saved_ms=-info['mean_ms'],saved_pct=100*(1-1/ratio),
                saved_pct_low=frac[0],saved_pct_high=frac[1]))
    return cases,extra,csv_bytes(pairs)


def tiers(flat,samples,proto):
    grouped={}
    rows=[]
    for target in ('Adaptive','Shuffle'):
        group=grouped[target]={}
        for tier in (39,42,45):
            ix=[r['round'] for r in flat if r['case']==target and r['calls']==tier]
            n=len(ix)
            info=group[str(tier)]=dict(n=n)
            if n:
                take=np.random.default_rng(proto['seed']).integers(n,size=(proto['bootstrap'],n))
                x=np.array(samples[target])[ix]
                b=x[take].mean(1)
                info.update(distribution(x),mean_ci95_ms=ci(b))
                for base in ('R17','F60'):
                    a=np.array(samples[base])[ix]
                    ba=a[take].mean(1)
                    info['extra_'+base]=dict(mean_ms=float((x-a).mean()),mean_ci95_ms=ci(b-ba),
                                              ratio=float(a.mean()/x.mean()),ratio_ci95=ci(ba/b))
            rows.append(dict(case=target,tier=tier,n=n,mean_ms=info.get('mean_ms',''),
                             p50_ms=info.get('p50_ms',''),p95_ms=info.get('p95_ms',''),
                             lower_mean_ms=info.get('mean_ci95_ms',['',''])[0],
                             upper_mean_ms=info.get('mean_ci95_ms',['',''])[1]))
        assert sum(v['n'] for v in group.values())==proto['rounds']
    return grouped,csv_bytes(rows)


def summarize(stage,g):
    manifest,_=locked_inputs()
    proto=protocol(stage)
    signature=canonical(proto)
    uuid=MAP[g]['visible']
    results=region(stage)/'results'
    folder=results/'latency_raw'/str(g)
    samples={k:[] for k in CASES}
    modules={k:[] for k in CASES}
    usage={k:Counter() for k in DYNAMIC}
    index={}

    flat=[]
    for j in range(proto['rounds']):
        byphase={}
        for phase in ('plain','replay'):
            path=folder/f'{phase}_{j:03d}.json'
            r=read_round(path,signature,phase,j,uuid)
            assert r['input']==manifest['b1'][j]['input_sha256']
            assert r['input_key']=={k:manifest['b1'][j][k] for k in ('wave','slot','suite','task_id','episode')}
            session=folder/(r['session']+'_'+phase+'_warm.json')
            if session.name not in index:
                warm=read(session)
                assert warm['signature']==signature and warm['uuid']==uuid and warm['phase']==phase
                assert len(warm['rounds'])==proto['warmup']
                for i,w in enumerate(warm['rounds']):check_samples(w,phase,i)
                index[session.name]=digest(session)
            assert index[session.name]==r['warm_sha256']
            index[path.name]=digest(path)
            byphase[phase]=r
        plain,replay=byphase['plain'],byphase['replay']

        for position,(a,b) in enumerate(zip(plain['samples'],replay['samples'],strict=True)):
            k=a['case']
            assert k==b['case'] and a['hashes']==b['hashes'] and a['path_id']==b['path_id']
            assert a['args_sha256']==b['args_sha256'] and a.get('routing')==b.get('routing')
            assert a.get('q')==b.get('q') and a.get('adaptive')==b.get('adaptive')
            samples[k].append(a['ms'])
            route=a.get('routing',{})
            load=plain['load']
            flat.append(dict(round=j,position=position,case=k,gpu=g,uuid=uuid,session=plain['session'],
                **plain['input_key'],input_sha256=plain['input'],noise_sha256=a['args_sha256'][-1],
                start_ns=a['start_ns'],end_ns=a['end_ns'],ms=a['ms'],path_id=a['path_id'],
                proposal_blocks=''.join(map(str,a['U'])) if a['U'] is not None else '',
                steps_slots=str(a['slots']),adaptive=a.get('adaptive',''),
                q39=a.get('q',['']*3)[0],q42=a.get('q',['']*3)[1],q45=a.get('q',['']*3)[2],
                proposal=route.get('proposal',''),score=route.get('score',''),gap=route.get('gap',''),
                gate=route.get('gate',''),accepted=int(route['gate']>0) if route else '',
                calls=a['calls'],command_sha256=a['hashes']['command'],
                load_round=plain['load_round'],util_percent=load['util_percent'],used_mib=load['used_mib'],
                free_mib=load['available_mib'],other_pids=' '.join(str(t) for t in load['pids'] if t!=plain['pid'])))
            if k in DYNAMIC:usage[k][str(a['path_id'])]+=1
            modules[k].append(line_for(b))
    table=[]
    for k,values in modules.items():
        for origin,key in sorted(set().union(*(v.keys() for v in values))):
            v=[q.get((origin,key),0.) for q in values]
            table.append(dict(case=k,source=origin,module=key,executed=sum(x>0 for x in v),**distribution(v)))
    content=csv_bytes(table)
    cases,extra,paired=intervals(samples,proto)
    matrix=csv_bytes(flat)
    summary=csv_bytes([dict(case=k,n=v['n'],mean_ms=v['mean_ms'],p50_ms=v['p50_ms'],p95_ms=v['p95_ms'],
                            lower_mean_ms=v['mean_ci95_ms'][0],upper_mean_ms=v['mean_ci95_ms'][1]) for k,v in cases.items()])
    grouped,conditional=tiers(flat,samples,proto)
    result=dict(status='PASS',gpu=g,uuid=uuid,signature=signature,protocol=proto,
                cases=cases,extra=extra,path_counts=usage,by_tier=grouped,
                tier_sha256=hashlib.sha256(conditional).hexdigest(),
                samples_sha256=hashlib.sha256(matrix).hexdigest(),summary_sha256=hashlib.sha256(summary).hexdigest(),
                module_sha256=hashlib.sha256(content).hexdigest(),paired_sha256=hashlib.sha256(paired).hexdigest(),files=index)
    return result,content,paired,matrix,summary,conditional


def verify(stage='formal'):
    results=region(stage)/'results'
    got=read(results/'latency.json')
    chosen=read(results/'latency_raw'/'selected.json')
    assert chosen=={k:got[k] for k in ('gpu','uuid','signature')}
    assert chosen==read(results/'latency_raw'/'device.json')
    expected,content,paired,matrix,summary,conditional=summarize(stage,got['gpu'])
    assert got==expected and content==(results/'module_latency.csv').read_bytes()
    assert paired==(results/'b1_paired.csv').read_bytes()
    assert matrix==(results/'b1_samples.csv').read_bytes()
    assert summary==(results/'b1_summary.csv').read_bytes()
    assert conditional==(results/'b1_tiers.csv').read_bytes()
    independent_timing(results,got)
    return got


def independent_timing(results,got):
    """Read-only cross-check from clock endpoints, independent of summary helpers."""
    root=results/'latency_raw'/str(got['gpu'])
    policies=('F60','P42','BS2-42','R17','Adaptive','Shuffle','Force39','Force42','Force45')
    previous=None
    durations={k:[] for k in policies}
    costs={k:[] for k in policies}
    def close(a,b):
        np.testing.assert_allclose(a,b,rtol=1.e-11,atol=1.e-10)
    for j in range(120):
        r=read(root/f'plain_{j:03d}.json')['record']
        assert r['uuid']==got['uuid'] and 'A800' in r['device']
        seq=[x['case'] for x in r['samples']]
        assert set(seq)==set(policies) and len(seq)==9
        if j%2:assert seq==previous[::-1]
        previous=seq
        for item in r['samples']:
            name=item['case']
            durations[name].append((item['end_ns']-item['start_ns'])/1_000_000.)
            costs[name].append(sum(len(row) for row in item['slots']))
            if name in policies[3:]:
                blocks={i+2 for i in item['U']}
                assert len(blocks)==3
                c=costs[name][-1]
                before=c==45 or (c==42 and item['routing']['gate']>0)
                after=c==39 or (c==42 and item['routing']['gate']>0)
                first=[i for i in range(30) if i<3 or i>=21 or (before and i in blocks)]
                second=[i for i in range(30) if not (after and i in blocks)]
                assert [first,second]==item['slots']
    def endpoints(v):return np.percentile(v,[2.5,97.5])
    def draws(n):return np.random.default_rng(42).choice(n,(20000,n),replace=True)
    ix=draws(120)
    series={k:np.array(v) for k,v in durations.items()}
    boot={k:x[ix].sum(1)/120 for k,x in series.items()}
    for k,x in series.items():
        row=got['cases'][k]
        assert row['n']==120
        close([row['mean_ms'],row['p50_ms'],row['p95_ms']],[sum(x)/120,np.median(x),np.quantile(x,.95)])
        close(row['mean_ci95_ms'],endpoints(boot[k]))
        for budget,info in got['by_tier'].get(k,{}).items():
            sub=x[np.array(costs[k])==int(budget)]
            assert info['n']==len(sub)
            if len(sub):
                close([info['mean_ms'],info['p50_ms'],info['p95_ms']],[sub.mean(),np.median(sub),np.quantile(sub,.95)])
                close(info['mean_ci95_ms'],endpoints(sub[draws(len(sub))].mean(1)))
    with (results/'b1_paired.csv').open() as f:
        compared=list(csv.DictReader(f))
    assert len(compared)==len({(x['baseline'],x['target']) for x in compared})==72
    for row in compared:
        t,b=row['target'],row['baseline']
        ref,trial=series[b],series[t]
        delta=trial-ref
        info=got['extra'][t][b]
        close(info['paired_ms'],delta)
        close([info['mean_ms'],info['ratio']],[delta.mean(),ref.sum()/trial.sum()])
        close(float(row['target_minus_baseline_ms']),delta.mean())
        close([float(row['lower_ms']),float(row['upper_ms'])],endpoints(boot[t]-boot[b]))
        close(float(row['baseline_over_target']),ref.sum()/trial.sum())
        close([float(row['ratio_lower']),float(row['ratio_upper'])],endpoints(boot[b]/boot[t]))
    with (results/'module_latency.csv').open() as f:
        modules=list(csv.DictReader(f))
    for k in ('Adaptive','Shuffle','Force39','Force42','Force45'):
        assert {'route_ms','budget_ms','vision_ms','host_sync_ms','action_ms','path_dispatch','return_cpu',
                'path_host_wait','gate','selector','action_step_1','action_step_2','vae','vision_prefill',
                'lookup','gripper','final_sync'}<={r['module'] for r in modules if r['case']==k and int(r['n'])==120}


def measure(stage,g):
    root=region(stage)
    results=root/'results'
    if (results/'latency.json').exists():
        verify(stage)
        return
    commit=results/'latency_raw'/'selected.json'
    if commit.exists():
        publish(stage,read(commit)['gpu'])
        return
    manifest,examples=locked_inputs()
    proto=protocol(stage)
    signature=canonical(proto)
    uuid=MAP[g]['visible']
    if occupancy(g).get('available_mib',0)<10600:raise SystemExit(75)
    # Keep all committed rounds on one GPU across clean restarts.
    chosen=results/'latency_raw'/'device.json'
    if chosen.exists() and read(chosen)['gpu']!=g:
        print('Resume timing on GPU',read(chosen)['gpu'],flush=True)
        raise SystemExit(75)
    require(g)
    import torch
    from dynamic21 import Dynamic,certify
    from dynamic17 import Dynamic as Frozen
    from budget21 import deck
    from paths14b import SHA
    from dynamic15 import as_static
    from step0c import hext
    from paths14b import DEFAULT_PROMPT
    from adapter.eval_libero import format_views,to_libero_actions
    from benchprofile import Timeline,instrument
    assert len(examples['b1'])==120 and SHA==manifest['model_sha256']
    assert MODEL_SHA==proto['original']['weights/router.pt']==digest(R17/'weights/router.pt')
    p=Dynamic('Adaptive')
    certify(p,stage,g)
    p.trace_calls=False
    plain={k:as_static(p,k) for k in CASES if k not in DYNAMIC}
    old=Frozen.__new__(Frozen)
    old.__dict__=p.__dict__.copy()
    old.host={n:torch.empty(n,dtype=torch.long,pin_memory=True) for n in (1,4)}
    old.case=old.route='R17'
    old.collection=False
    old.active=old.force=old.timer=None
    plain['R17']=old
    for k in NEW:
        q=copy.copy(p)
        q.case=q.route=k
        q.override=[FORCED[k]] if k in FORCED else None
        plain[k]=q
    decks=[deck(key(row),p.budget.counts) for row in manifest['b1']]
    assert all(int(x[0])==first_draw(row,proto['counts']) for x,row in zip(decks,manifest['b1'],strict=True))
    assert plain['R17'].router is p.router and p.collect and p.force is None
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in p.net.modules())
    assert all(q.net is p.net and q.text is p.text and not q.trace_calls for q in plain.values())
    for data in examples['b1']:
        p.text(DEFAULT_PROMPT.format(task=data[0][3]))
    session=str(time.time_ns())+'_'+str(os.getpid())
    folder=results/'latency_raw'/str(g)
    folder.mkdir(parents=True,exist_ok=True)
    print(now(),'benchmark start',g,uuid,torch.cuda.get_device_name(),signature,flush=True)
    assert 'A800' in torch.cuda.get_device_name()

    @torch.inference_mode()
    def serve(policy,case,data,j):
        torch.cuda.synchronize()
        start=clock()
        images=torch.stack([format_views((a,w)) for a,w,s,t in data])
        states=torch.as_tensor(np.stack([s for a,w,s,t in data]))
        prompts=[DEFAULT_PROMPT.format(task=t) for a,w,s,t in data]
        args=policy.inputs(images,states,prompts)
        if case=='Shuffle':policy.override=[int(decks[j][0])]
        raw=policy.plan(args).cpu().numpy()
        commands=[to_libero_actions(r) for r in raw]
        torch.cuda.synchronize()
        stop=clock()
        return evidence(policy,case,args,raw,commands,start,stop)

    @torch.inference_mode()
    def replay(policy,case,data,j):
        timer.reset()
        torch.cuda.synchronize()
        start=clock()
        images=torch.stack([format_views((a,w)) for a,w,s,t in data])
        states=torch.as_tensor(np.stack([s for a,w,s,t in data]))
        images_end=clock()
        prompts=[DEFAULT_PROMPT.format(task=t) for a,w,s,t in data]
        text_end=clock()
        args=policy.inputs(images,states,prompts)
        details=[]
        if case=='Shuffle':
            begin_lookup=clock()
            policy.override=[int(decks[j][0])]
            timer.host('shuffle_lookup',begin_lookup,clock())
        device_result=policy.plan(args,details=details)
        transfer=clock()
        raw=device_result.cpu().numpy()
        timer.host('return_cpu',transfer,clock())
        timer.mark('return_cpu')
        grip=clock()
        commands=[to_libero_actions(r) for r in raw]
        final=clock()
        torch.cuda.synchronize()
        stop=clock()
        timer.host('input',start,images_end)
        timer.host('prompt',images_end,text_end)
        timer.host('gripper',grip,final)
        timer.host('final_sync',final,stop)
        v=evidence(policy,case,args,raw,commands,start,stop)
        v.update(timer.done(),velocities=[hext(s[-2]) for s in details],states=[hext(s[-1]) for s in details])
        return v

    def evidence(policy,k,args,raw,commands,start,stop):
        assert not policy.calls and raw.shape==(1,8,7) and np.isfinite(raw).all()
        assert raw_sha(args[-1][0].cpu().numpy())==manifest['noise_sha256']
        hashes=dict(physical=raw_sha(raw),command=raw_sha(commands),normalized=raw_sha(policy.last_normalized.cpu().numpy()))
        if k in DYNAMIC:
            path_id=policy.ids[0]
            slots=policy.batch_slots
            hashes['features']=hext(policy.features)
            hashes['scores']=hext(policy.scores)
            hashes['hidden']=hext(policy.h)
        else:
            path_id={'P42':0,'BS2-42':1}.get(k,k)
            slots=list(map(list,policy.path_key))
        u=list(PATHS[int(policy.proposal[0])]) if k in DYNAMIC else None
        sample=dict(case=k,start_ns=start,end_ns=stop,ms=(stop-start)*1e-6,hashes=hashes,U=u,
                    path_id=path_id,slots=slots,calls=sum(map(len,slots)),args_sha256=[hext(t) for t in args])
        if k in DYNAMIC:
            rec=policy.routing(0)
            del rec['h']
            sample['routing']=rec
        if k in NEW:
            sample['q']=[float(v[0]) for v in (policy.q39,policy.q42,policy.q45)]
            sample['adaptive']=policy.adaptive[0]
            assert sample['calls']==policy.tiers[0]
        return sample

    for phase in ('plain','replay'):
        def target(j):return folder/f'{phase}_{j:03d}.json'
        missing=[]
        for j in range(proto['rounds']):
            if target(j).is_file():read_round(target(j),signature,phase,j,uuid)
            else:missing.append(j)
        if not missing:continue
        if phase=='plain':
            policies,run=plain,serve
        else:
            timer=Timeline()
            bind=instrument(timer)
            policies={k:bind(copy.copy(v)) for k,v in plain.items() if k not in DYNAMIC}
            for k in DYNAMIC:
                live=copy.copy(plain[k])
                live.inputs=types.MethodType(policies['P42'].inputs.__func__,live)
                live.timer=timer
                policies[k]=live
            run=replay
        def one(j):
            samples=[run(policies[k],k,examples['b1'][j],j) for k in order(j)]
            check_samples(samples,phase,j)
            if phase=='replay':
                for sample in samples:line_for(sample)
            return samples
        warm=folder/(session+'_'+phase+'_warm.json')
        values=[]
        for j in range(proto['warmup']):
            if j%5==0:print(now(),phase,'warm',j,flush=True)
            values.append(one(j))
        atomic(warm,dict(signature=signature,uuid=uuid,phase=phase,rounds=values))
        warm_sha=digest(warm)
        for j in missing:
            if j%5==0 or j==missing[0]:
                load=occupancy(g)
                load_round=j
                print(now(),phase,j,load,flush=True)
                if load.get('available_mib',0)<3000:raise SystemExit(75)
            samples=one(j)
            if phase=='replay':
                control=read_round(folder/f'plain_{j:03d}.json',signature,'plain',j,uuid)
                for v,w in zip(samples,control['samples'],strict=True):
                    assert v['hashes']==w['hashes'] and v['U']==w['U'],('replay drift',j,v['case'])
            r=dict(signature=signature,phase=phase,j=j,session=session,uuid=uuid,warm_sha256=warm_sha,
                input=manifest['b1'][j]['input_sha256'],samples=samples,load=load,utc=now(),device=torch.cuda.get_device_name(),
                pid=os.getpid(),load_round=load_round,
                input_key={k:manifest['b1'][j][k] for k in ('wave','slot','suite','task_id','episode')},
                peak_MiB=torch.cuda.max_memory_allocated()/2**20,free_MiB=torch.cuda.mem_get_info()[0]/2**20)
            if phase=='plain' and j==0:atomic(chosen,dict(gpu=g,uuid=uuid,signature=signature))
            atomic(target(j),dict(record=r,sha256=canonical(r)))
    # Only a complete single-device group may commit. A restart between the
    # summary writes always completes the same group's publication.
    atomic(commit,dict(gpu=g,uuid=uuid,signature=signature))
    publish(stage,g)


def publish(stage,g):
    results=region(stage)/'results'
    result,csv_data,paired,matrix,summary,conditional=summarize(stage,g)
    atomic(results/'b1_tiers.csv',conditional,raw=True)
    atomic(results/'b1_samples.csv',matrix,raw=True)
    atomic(results/'b1_summary.csv',summary,raw=True)
    atomic(results/'module_latency.csv',csv_data,raw=True)
    atomic(results/'b1_paired.csv',paired,raw=True)
    atomic(results/'latency.json',result)
    verify(stage)
    print(now(),'B1 verified',result['cases'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        locked_inputs(write=True)
        print('B1 locked',digest(INPUT_PLAN))
    elif args.verify:
        print(verify()['cases'])
    else:
        with (D/'run/latency.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:measure('formal',int(os.environ['R08_GPU']))
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    traceback.print_exc()
                    raise SystemExit(75)
                raise
