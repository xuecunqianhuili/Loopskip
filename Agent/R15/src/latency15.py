"""Paired R15 B1 timing, uninstrumented requests followed by an exact-output event replay."""
import argparse, copy, csv, fcntl, io, os, sys, time, traceback, types
from collections import defaultdict
from pathlib import Path
import numpy as np
from evalproto import D, region, make, PATHS, canonical, raw_sha, atomic, digest, read, now, occupancy, MAP, require, BASE14

CASES=('R15','BS2-42','P42','F60')
clock=time.perf_counter_ns


def order(j):
    offset=(j//2)%4
    cases=CASES[offset:]+CASES[:offset]
    return list(reversed(cases)) if j%2 else list(cases)


def protocol(stage):
    return dict(deployment=make(stage),source=digest(__file__),
        timing=[digest(BASE14/'src'/k) for k in ('benchio.py','benchprofile.py')],
        inputs=digest(BASE14/'checks/bench/observations.json'),
        warmup=1 if stage=='smoke' else 20,rounds=1 if stage=='smoke' else 120,
        cases=list(CASES),order='rotate every pair, alternating forward/reverse',
        wall='synchronized input views, text, noise through CPU actions and final synchronization',
        replay='CPU timers and stream events overlap. Summaries include zero for skipped rounds.')


def distribution(values):
    x=np.asarray(values,dtype=np.float64)
    assert x.ndim==1 and len(x)>0 and np.isfinite(x).all()
    return dict(n=len(x),mean_ms=float(x.mean()),p50_ms=float(np.percentile(x,50)),p95_ms=float(np.percentile(x,95)))


def read_round(path,signature,phase,j,uuid):
    d=read(path)
    r=d['record']
    assert canonical(r)==d['sha256']
    assert r['signature']==signature and r['phase']==phase and r['j']==j and r['uuid']==uuid
    assert [v['case'] for v in r['samples']]==order(j)
    for v in r['samples']:
        assert v['start_ns']<v['end_ns'] and v['ms']==(v['end_ns']-v['start_ns'])*1e-6
        assert v['calls']==(60 if v['case']=='F60' else 42)
        if v['case']=='R15':assert tuple(v['U']) in PATHS
    return r


def summarize(stage,g):
    proto=protocol(stage)
    signature=canonical(proto)
    uuid=MAP[g]['visible']
    results=region(stage)/'results'
    folder=results/'latency_raw'/str(g)
    samples={k:[] for k in CASES}
    modules={k:[] for k in CASES}
    index={}
    for j in range(proto['rounds']):
        byphase={}
        for phase in ('plain','replay'):
            path=folder/f'{phase}_{j:03d}.json'
            r=read_round(path,signature,phase,j,uuid)
            session=folder/(r['session']+'_'+phase+'_warm.json')
            assert digest(session)==r['warm_sha256']
            warm=read(session)
            assert warm['signature']==signature and len(warm['rounds'])==proto['warmup']
            assert all([u['case'] for u in w]==order(i) for i,w in enumerate(warm['rounds']))
            index[session.name]=r['warm_sha256']
            index[path.name]=digest(path)
            byphase[phase]=r
        plain,replay=byphase['plain'],byphase['replay']
        assert plain['input']==replay['input']
        for a,b in zip(plain['samples'],replay['samples'],strict=True):
            k=a['case']
            assert k==b['case'] and a['hashes']==b['hashes'] and a['U']==b['U']
            samples[k].append(a['ms'])
            line={}
            for name,x,y in b['cpu_ns']:
                assert 0<x<=y and ('host',name) not in line
                line['host',name]=(y-x)*1e-6
            previous=0.
            for name,t in b['cuda_ms']:
                assert previous<=t and ('stream',name) not in line
                line['stream',name]=t-previous
                previous=t
            assert all(('stream',name) in line for name in ('vae','1.update','2.update','return_cpu'))
            if k=='R15':
                assert all(('stream',name) in line for name in ('pool','normalize_mlp_select','dispatch'))
                line['aggregate','route_ms']=sum(line['stream',name] for name in ('pool','normalize_mlp_select','dispatch'))
            for jstep in (1,2):
                line['aggregate',f'action_step_{jstep}']=sum(t for (source,name),t in line.items() if
                                                source=='stream' and name.startswith(str(jstep)+'.'))
                for rnd in (1,2,3,4):
                    line.setdefault(('stream',f'{jstep}.core{rnd}'),0.)
            modules[k].append(line)
    table=[]
    for k,values in modules.items():
        for origin,key in sorted(set().union(*(v.keys() for v in values))):
            v=[q.get((origin,key),0.) for q in values]
            table.append(dict(case=k,source=origin,module=key,executed=sum(x>0 for x in v),**distribution(v)))
    f=io.StringIO(newline='')
    wr=csv.DictWriter(f,list(table[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(table)
    content=f.getvalue().encode()
    cases={k:distribution(v) for k,v in samples.items()}
    savings={}
    for k in CASES[1:]:
        diff=np.array(samples[k])-np.array(samples['R15'])
        savings[k]=dict(**distribution(diff),percent=float(100*diff.mean()/cases[k]['mean_ms']),
                        paired_ms=diff.tolist())
    import hashlib
    result=dict(status='PASS',gpu=g,uuid=uuid,signature=signature,protocol=proto,
                cases=cases,savings=savings,module_sha256=hashlib.sha256(content).hexdigest(),files=index)
    return result,content


def verify(stage='formal'):
    results=region(stage)/'results'
    got=read(results/'latency.json')
    expected,content=summarize(stage,got['gpu'])
    assert got==expected and content==(results/'module_latency.csv').read_bytes()
    return got


def measure(stage,g):
    root=region(stage)
    results=root/'results'
    results.mkdir(exist_ok=True,parents=True)
    if (results/'latency.json').exists():
        verify(stage)
        return
    import benchio
    manifest,examples=benchio.dataset()
    proto=protocol(stage)
    signature=canonical(proto)
    uuid=MAP[g]['visible']
    if occupancy(g).get('available_mib',0)<10600:raise SystemExit(75)
    require(g)
    import torch
    from dynamic15 import Dynamic,as_static,certify,WEIGHT,SHA
    from paths14b import DEFAULT_PROMPT
    from adapter.eval_libero import format_views,to_libero_actions
    from benchprofile import Timeline,instrument
    assert digest(WEIGHT)==SHA and len(examples['b1'])==120
    p=Dynamic(root/'weights/router.pt')
    certify(p,stage,g)
    p.trace_calls=False
    plain={k:p if k=='R15' else as_static(p,k) for k in CASES}
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in p.net.modules())
    assert all(q.net is p.net and q.text is p.text and not q.trace_calls for q in plain.values())
    for data in examples['b1']:
        p.text(DEFAULT_PROMPT.format(task=data[0][3]))
    session=str(time.time_ns())+'_'+str(os.getpid())
    folder=results/'latency_raw'/str(g)
    folder.mkdir(parents=True,exist_ok=True)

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
        raw=policy.plan(args).cpu().numpy()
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
        v.update(timer.done())
        return v

    def evidence(policy,k,args,raw,commands,start,stop):
        assert not policy.calls and raw.shape==(1,8,7) and np.isfinite(raw).all()
        assert raw_sha(args[-1][0].cpu().numpy())==manifest['noise_sha256']
        hashes=dict(physical=raw_sha(raw),command=raw_sha(commands),normalized=raw_sha(policy.last_normalized.cpu().numpy()))
        u=list(PATHS[policy.ids[0]]) if k=='R15' else None
        n=sum(map(len,policy.batch_slots if k=='R15' else policy.path_key))
        return dict(case=k,start_ns=start,end_ns=stop,ms=(stop-start)*1e-6,hashes=hashes,U=u,calls=n)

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
            policies={k:bind(copy.copy(v)) for k,v in plain.items() if k!='R15'}
            live=copy.copy(p)
            live.inputs=types.MethodType(policies['P42'].inputs.__func__,live)
            live.timer=timer
            policies['R15']=live
            run=replay
        def one(j):
            return [run(policies[k],k,examples['b1'][j]) for k in order(j)]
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
                print(now(),phase,j,load,flush=True)
                if load.get('available_mib',0)<3000:raise SystemExit(75)
            samples=one(j)
            if phase=='replay':
                control=read_round(folder/f'plain_{j:03d}.json',signature,'plain',j,uuid)
                for v,w in zip(samples,control['samples'],strict=True):
                    assert v['hashes']==w['hashes'] and v['U']==w['U'],('replay drift',j,v['case'])
            r=dict(signature=signature,phase=phase,j=j,session=session,uuid=uuid,warm_sha256=warm_sha,
                input=manifest['b1'][j]['input_sha256'],samples=samples,load=load,utc=now(),
                peak_MiB=torch.cuda.max_memory_allocated()/2**20,free_MiB=torch.cuda.mem_get_info()[0]/2**20)
            atomic(target(j),dict(record=r,sha256=canonical(r)))
    result,csv_data=summarize(stage,g)
    atomic(results/'module_latency.csv',csv_data,raw=True)
    atomic(results/'latency.json',result)
    verify(stage)
    print(now(),'B1 verified',result['cases'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    stage='smoke' if args.smoke else 'formal'
    if args.verify:
        print(verify(stage)['cases'])
    else:
        with (D/'run/latency.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:measure(stage,int(os.environ['R08_GPU']))
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    traceback.print_exc()
                    raise SystemExit(75)
                raise
