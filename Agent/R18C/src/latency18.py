"""R18C paired B1 benchmark. Raw files are committed by complete round, never by case."""
import argparse,copy,csv,fcntl,hashlib,io,os,time,traceback,types
from collections import Counter
import numpy as np
from evalproto import N5,D,region,make,PATHS,LOGICAL,canonical,raw_sha,atomic,digest,read,now,occupancy,MAP,require,BASE14

CASES=('F150','P90-B','BS5-90','F60','P42','BS2-42','R17','R18C')
DYNAMIC=CASES[-2:]
CALLS={'F150':150,'F60':60,'P90-B':90,'BS5-90':90,'R18C':90}
R17=D.parent/'R17'
INPUT_PLAN=D/'plans/b1.json'
MODEL_SHA='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
DEPLOY_SHA='a9c8df79dd8c4d0f9296de41c3217e32b20e9529daf7585f9e82ae3487318281'
assert D.name=='R18C' and __debug__
clock=time.perf_counter_ns


def order(j):
    offset=(j//2)%8 if j<112 else j-112-j%2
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
    assert all(Counter(x['order'][i] for x in entries)==dict.fromkeys(CASES,15) for i in range(8))
    assert digest(R17/'plans/deployment.json')==DEPLOY_SHA and digest(R17/'weights/router.pt')==MODEL_SHA
    old=read(D.parent/'R18B/plans/b1.json')['spec']['inputs']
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
    return dict(deployment=make(stage),source=digest(__file__),
        original={f:digest(R17/f) for f in ('src/dynamic17.py','plans/deployment.json','weights/router.pt')},
        lock_sha256=digest(INPUT_PLAN),
        timing=[digest(BASE14/'src'/k) for k in ('benchio.py','benchprofile.py')],
        inputs=digest(BASE14/'checks/bench/observations.json'),warmup=20,rounds=120,
        cases=list(CASES),order='rotate every pair, alternating forward/reverse',
        wall='synchronized input views, text, noise through CPU actions and final synchronization',
        interval='paired bootstrap entire eight-policy rounds, mean difference and ratio of means',
        extra='target minus reference in ms',ratio='mean of reference divided by mean of target',
        seed=42,bootstrap=20000,replay='Host and stream overlap. Skipped rounds count as 0.')


def distribution(values):
    x=np.asarray(values,dtype=np.float64)
    assert x.ndim==1 and len(x)>0 and np.isfinite(x).all()
    return dict(n=len(x),mean_ms=float(x.mean()),p50_ms=float(np.percentile(x,50)),p95_ms=float(np.percentile(x,95)))


def check_samples(samples,phase,j):
    assert [v['case'] for v in samples]==order(j)
    prev=0
    for v in samples:
        assert prev<=v['start_ns']<v['end_ns'] and v['ms']==(v['end_ns']-v['start_ns'])*1e-6
        prev=v['end_ns']
        k=v['case']
        assert v['calls']==CALLS.get(k,42)==sum(map(len,v['slots']))
        paths=N5 if k in ('P90-B','BS5-90','R18C') else LOGICAL
        if k in DYNAMIC:
            assert 0<=v['path_id']<=20 and tuple(v['U'])==PATHS[v['path_id']] and paths[v['path_id']]==v['slots']
        elif k in ('P90-B','BS5-90','BS2-42','P42'):
            assert v['path_id']==int(k.startswith('BS')) and paths[v['path_id']]==v['slots']
        else:assert v['path_id']==k and all(row==list(range(30)) for row in v['slots'])
        assert ('cpu_ns' in v)==('cuda_ms' in v)==(phase=='replay')
    bycase={s['case']:s for s in samples}
    assert len({tuple(s['args_sha256']) for s in samples})==1
    a,b=bycase['R17'],bycase['R18C']
    if a['hashes']['features']==b['hashes']['features']:
        assert a['routing']==b['routing']
        for key in ('scores','hidden'):assert a['hashes'][key]==b['hashes'][key]
    for k in DYNAMIC:
        rec=bycase[k]['routing']
        assert np.isfinite([rec['score'],rec['gap'],rec['gate']]).all()
        assert 1<=rec['proposal']<=20 and rec['gap']>=0
        index=bycase[k]['path_id']
        assert index==(rec['proposal'] if rec['gate']>0 else 0)
        if index in (0,1):
            tag=('P42','BS2-42') if k=='R17' else ('P90-B','BS5-90')
            base=bycase[tag[index]]
            assert all(bycase[k]['hashes'][key]==base['hashes'][key] for key in ('command','normalized','physical'))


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
        assert 0<x<=y and ('host',name) not in line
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
        assert all(('stream',name) in line for name in names)
        assert ('host','path_host_wait') in line
        line['aggregate','route_ms']=sum(line['stream',name] for name in names)
    for jstep in range(1,1+len(sample['slots'])):
        line['aggregate',f'action_step_{jstep}']=sum(t for (source,name),t in line.items()
                                                    if source=='stream' and name.startswith(str(jstep)+'.'))
        for rnd in (1,2,3,4):
            line.setdefault(('stream',f'{jstep}.core{rnd}'),0.)
    return line


def csv_bytes(table):
    f=io.StringIO(newline='')
    wr=csv.DictWriter(f,list(table[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(table)
    return f.getvalue().encode()


def intervals(samples,proto):
    n=proto['rounds']
    pick=np.random.default_rng(proto['seed']).integers(n,size=(proto['bootstrap'],n))
    boot={k:np.asarray(v)[pick].mean(1) for k,v in samples.items()}
    def ci(values):return np.quantile(values,[.025,.975]).tolist()
    cases={k:dict(**distribution(v),mean_ci95_ms=ci(boot[k])) for k,v in samples.items()}
    pairs=[]
    extra={}
    for target,base in [('R18C',x) for x in ['F150','BS5-90','P90-B']]+[('R17',x) for x in ['F60','BS2-42','P42','F150']]:

        diff=np.asarray(samples[target])-np.asarray(samples[base])
        ratio=cases[base]['mean_ms']/cases[target]['mean_ms']
        d=ci(boot[target]-boot[base])
        r=ci(boot[base]/boot[target])
        info=dict(**distribution(diff),mean_ci95_ms=d,ratio=ratio,ratio_ci95=r)
        frac=ci(100*(1-boot[target]/boot[base]))
        extra[target+'_'+base]=dict(**info,paired_ms=diff.tolist(),saving_pct=100*(1-1/ratio),saving_ci95_pct=frac)
        pairs.append(dict(baseline=base,target=target,n=n,baseline_ms=cases[base]['mean_ms'],
            target_ms=cases[target]['mean_ms'],target_minus_baseline_ms=info['mean_ms'],lower_ms=d[0],
            upper_ms=d[1],median_extra_ms=info['p50_ms'],baseline_over_target=ratio,
            ratio_lower=r[0],ratio_upper=r[1],saved_ms=-info['mean_ms'],saved_pct=100*(1-1/ratio),saved_pct_low=frac[0],saved_pct_high=frac[1]))
    return cases,extra,csv_bytes(pairs)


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
    feature_diff=[]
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
        routes={v['case']:v for v in plain['samples']}
        if routes['R17']['hashes']['features']!=routes['R18C']['hashes']['features']:feature_diff.append(j)
        for position,(a,b) in enumerate(zip(plain['samples'],replay['samples'],strict=True)):
            k=a['case']
            assert k==b['case'] and a['hashes']==b['hashes'] and a['path_id']==b['path_id']
            assert a['args_sha256']==b['args_sha256'] and a.get('routing')==b.get('routing')
            samples[k].append(a['ms'])
            route=a.get('routing',{})
            load=plain['load']
            flat.append(dict(round=j,position=position,case=k,gpu=g,uuid=uuid,session=plain['session'],
                **plain['input_key'],input_sha256=plain['input'],noise_sha256=a['args_sha256'][-1],
                start_ns=a['start_ns'],end_ns=a['end_ns'],ms=a['ms'],path_id=a['path_id'],
                mask=(''.join(map(str,a['U'])) or ('P90-B' if k in ('R18C','P90-B') else 'P42')) if a['U'] is not None else k,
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
    result=dict(status='PASS',gpu=g,uuid=uuid,signature=signature,protocol=proto,
                cases=cases,extra=extra,path_counts=usage,feature_difference_rounds=feature_diff,
                samples_sha256=hashlib.sha256(matrix).hexdigest(),summary_sha256=hashlib.sha256(summary).hexdigest(),
                module_sha256=hashlib.sha256(content).hexdigest(),paired_sha256=hashlib.sha256(paired).hexdigest(),files=index)
    return result,content,paired,matrix,summary


def verify(stage='formal'):
    results=region(stage)/'results'
    got=read(results/'latency.json')
    chosen=read(results/'latency_raw'/'selected.json')
    assert chosen=={k:got[k] for k in ('gpu','uuid','signature')}
    expected,content,paired,matrix,summary=summarize(stage,got['gpu'])
    assert got==expected and content==(results/'module_latency.csv').read_bytes()
    assert paired==(results/'b1_paired.csv').read_bytes()
    assert matrix==(results/'b1_samples.csv').read_bytes()
    assert summary==(results/'b1_summary.csv').read_bytes()
    from timing_verify18 import verify as independent_timing
    independent_timing()
    return got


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
    require(g)
    import torch
    from dynamic18 import Dynamic,with_r17
    from check18 import certify
    from paths14b import SHA
    from dynamic15 import as_static
    from step0c import hext
    from paths14b import DEFAULT_PROMPT
    from adapter.eval_libero import format_views,to_libero_actions
    from benchprofile import Timeline,instrument
    assert len(examples['b1'])==120 and SHA==manifest['model_sha256']
    assert MODEL_SHA==proto['original']['weights/router.pt']==digest(root/'weights/router.pt')
    p=Dynamic(root/'weights/router.pt')
    certify(p,stage,g)
    p.trace_calls=False
    plain={k:as_static(p,k) for k in CASES if k not in DYNAMIC}
    plain.update(R17=with_r17(p),R18C=p)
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
    def serve(policy,case,data):
        torch.cuda.synchronize()
        start=clock()
        images=torch.stack([format_views((a,w)) for a,w,s,t in data])
        states=torch.as_tensor(np.stack([s for a,w,s,t in data]))
        prompts=[DEFAULT_PROMPT.format(task=t) for a,w,s,t in data]
        args=policy.inputs(images,states,prompts)
        raw=policy.plan(args).cpu().numpy()
        commands=[to_libero_actions(r) for r in raw]
        torch.cuda.synchronize()
        stop=clock()
        return evidence(policy,case,args,raw,commands,start,stop)

    @torch.inference_mode()
    def replay(policy,case,data):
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
        raw=policy.plan(args,details=details).cpu().numpy()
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
            path_id={'P42':0,'BS2-42':1,'P90-B':0,'BS5-90':1}.get(k,k)
            slots=list(map(list,policy.path_key))
        u=list(PATHS[path_id]) if isinstance(path_id,int) else None
        sample=dict(case=k,start_ns=start,end_ns=stop,ms=(stop-start)*1e-6,hashes=hashes,U=u,
                    path_id=path_id,slots=slots,calls=sum(map(len,slots)),args_sha256=[hext(t) for t in args])
        if k in DYNAMIC:
            rec=policy.routing(0)
            del rec['h']
            sample['routing']=rec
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
            samples=[run(policies[k],k,examples['b1'][j]) for k in order(j)]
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
            atomic(target(j),dict(record=r,sha256=canonical(r)))
    # Only a complete single-device group may commit. A restart between the
    # three summary writes always completes the same group's publication.
    atomic(commit,dict(gpu=g,uuid=uuid,signature=signature))
    publish(stage,g)


def publish(stage,g):
    results=region(stage)/'results'
    result,csv_data,paired,matrix,summary=summarize(stage,g)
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
