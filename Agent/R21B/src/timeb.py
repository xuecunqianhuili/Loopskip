"""R21B isolated first-input reconstruction and interleaved single-request timing."""
import argparse
from collections import Counter
from copy import copy
import re
import csv
import fcntl
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import time

import numpy as np

from evalproto import D, MAP, PATHS, LOGICAL, atomic, canonical, digest, now, occupancy, raw_sha, read, rendering, require
from paths21 import LOGICAL21

R17 = D.parent/'R17'
R21 = D.parent/'R21'
OLD_SHA = '2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
F5 = '4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
NOISE = '4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
DEV = D/'dev/b1_inputs'
STEPS = 120
WARMUP = 20
clock = time.perf_counter_ns
assert D.name == 'R21B' and Path.cwd() == D and __debug__


def dev_entries():
    """Use the first three native dev roots for every task, fixed before looking at scores."""
    manifest = R17/'plans/roots.jsonl'
    raw = read(R17/'checks/mothers.json')
    assert raw['status']=='PASS' and len(raw['records'])==640
    roots = [json.loads(x) for x in manifest.read_bytes().splitlines()]
    assert len(roots)==2560
    entries=[]
    for i,root in enumerate(roots):
        if root['split']!='dev' or root['root_index'] not in (0,1,2):
            continue
        wave,slot=divmod(i,4)
        assert root['slot']==slot
        file=R17/f'collection/mother/{wave:04d}.json'
        assert digest(file)==raw['records'][wave]
        data=read(file)
        assert data['wave']==wave and data['kind']=='mother'
        assert data['signature']==raw['signature'] and data['sha256']==canonical(data['rows'])
        row=data['rows'][slot]
        assert row['root_key']==root['root_key'] and row['slot']==slot
        step=row['plans'][0]
        assert step['step']==0 and step['noise_sha256']==NOISE and step['id']==0
        info={k:step[k] for k in ('state','input_sha256','proprio_sha256','rgb_sha256','cameras')}
        identity={k:root[k] for k in ('slot','suite','task_id','split','root_index','root_key')}
        entries.append((root,dict(wave=wave,mother_sha256=raw['records'][wave],**identity,**info)))
    assert len(entries)==len({e['root_key'] for _,e in entries})==STEPS
    assert len(set((e['suite'],e['task_id'],e['root_index']) for _,e in entries))==STEPS
    assert Counter(e['root_index'] for _,e in entries)=={0:40,1:40,2:40}
    spec=dict(rows=[e for _,e in entries],roots=digest(manifest),mothers=digest(R17/'checks/mothers.json'),
              env=digest(R17/'src/env17.py'),input='R17 dev native roots 0,1,2 per task, after 30 settling steps, before first plan')
    return entries,dict(spec=spec,signature=canonical(spec))


def sample_path(e):
    return DEV/(e['root_key']+'.npz')


def dev_sample(e):
    with np.load(sample_path(e),allow_pickle=False) as f:
        a,w,s=f['agentview'],f['wrist'],f['state']
        t=str(f['task'])
        assert str(f['root_key'])==e['root_key'] and str(f['reference'])==canonical(e)
        assert str(f['simulator_state'])==e['state']
    assert a.shape==w.shape==(256,256,3) and a.dtype==w.dtype==np.uint8
    assert s.shape==(8,) and np.isfinite(s).all()
    assert [sha256(x.tobytes()).hexdigest() for x in (a,w)]==e['cameras']
    rgb=sha256(a.tobytes()+w.tobytes()).hexdigest()
    assert rgb==e['rgb_sha256'] and raw_sha(s)==e['proprio_sha256']
    assert canonical([rgb,raw_sha(s),t,0,0.])==e['input_sha256']
    return a,w,s,t


def capture_dev(part=0,parts=1):
    """No actions, model weights or new rollouts. Compare all reset and RGB evidence."""
    assert 1<=parts<=40 and 0<=part<parts
    entries,lock=dev_entries()
    assert lock==read(D/'plans/b1_dev.json')
    subset=[item for i,item in enumerate(entries) if (i//3)%parts==part]
    g=int(os.environ['R08_GPU'])
    rendering()
    from env17 import Sim
    from collect17 import hashes
    sim=Sim()
    try:
        for i,(root,e) in enumerate(subset,1):
            path=sample_path(e)
            if not path.exists():
                obs=sim.reset(root)
                assert obs['physical_step']==0 and obs['contact_delta']==0.
                state=sim.state()
                assert state==e['state'],('R17 dev state drift',e['root_key'])
                assert all(e[k]==v for k,v in hashes(obs).items()),('R17 dev RGB drift',e['root_key'])
                f=io.BytesIO()
                np.savez(f,agentview=obs['images']['agentview'],wrist=obs['images']['wrist'],
                         state=obs['states'],task=obs['task_description'],root_key=e['root_key'],
                         reference=canonical(e),simulator_state=state)
                atomic(path,f.getvalue(),raw=True)
            dev_sample(e)
            print(now(),'R17 dev first observation verified',g,i,len(subset),e['suite'],e['task_id'],e['root_index'],flush=True)
    finally:
        sim.close()


def dev_dataset():
    entries,lock=dev_entries()
    assert lock==read(D/'plans/b1_dev.json')
    cases=[]
    rows=[]
    for _,e in sorted(entries,key=lambda z:z[1]['root_index']):
        cases.append([dev_sample(e)])
        rows.append(dict(**e,sha256=digest(sample_path(e))))
    return rows,cases


FORMAL=('F60','BS2-42','R17','R21','Adaptive','Shuffle')
STATIC=('F60','BS2-42')
B1_SHA='939bb0ded68fa804d6116132e82f80deeb3aefdb8abf49304be12b94a06c8cf4'


def formal_dataset():
    """Read only the signed input list and actual saved pixels. Never load episode outcomes."""
    manifest=R21/'plans/b1.json'
    assert digest(manifest)==B1_SHA
    lock=read(manifest)
    assert lock['signature']==canonical(lock['spec']) and lock['spec']['model']==F5 and lock['spec']['noise']==NOISE
    records=lock['spec']['inputs']
    assert len(records)==STEPS and Counter(v['episode'] for v in records)=={0:40,17:40,34:40}
    assert len({(v['suite'],v['task_id'],v['episode']) for v in records})==STEPS
    rows=[]
    samples=[]
    for j,r in enumerate(records):
        assert j==r['round']
        path=D.parent/'R14B/checks/first'/f"wave_{r['wave']:03d}.npz"
        i=r['slot']
        with np.load(path,allow_pickle=False) as f:
            a,w,s=f['agentview'][i],f['wrist'][i],f['states'][i]
            t=str(f['tasks'][i])
        assert a.shape==w.shape==(256,256,3) and a.dtype==w.dtype==np.uint8
        assert s.shape==(8,) and np.isfinite(s).all() and t==r['task']
        rgb=sha256(a.tobytes()+w.tobytes()).hexdigest()
        assert rgb==r['first_frame'] and canonical([rgb,raw_sha(s),t,0,0.])==r['input_sha256']
        rows.append({k:v for k,v in r.items() if k not in ('order','task')})
        samples.append([(a,w,s,t)])
    return rows,samples


def cases_and_dir(dev):
    if dev is None:return FORMAL,D/'results'
    assert dev and len(dev)==len(set(dev))
    assert all(re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]*',k) and k not in STATIC+('R17','Shuffle','Adaptive') for k in dev)
    return ('R17',*dev),D/'dev/timing'/('+'.join(dev))


def order(cases,j):
    offset=(j//2)%len(cases)
    names=cases[offset:]+cases[:offset]
    return list(names if j%2==0 else reversed(names))


def protocol(dev):
    from bundle import spec
    cases,out=cases_and_dir(dev)
    configs={}
    for case in cases:
        if case in STATIC:continue
        s=spec(case)
        configs[case]={k:s[k] for k in ('signature','router_sha256','eta','counts')}
        assert np.isfinite(s['eta']) and float(np.float32(s['eta']))==s['eta']
    if dev is None:
        assert (D/'plans/deployment.json').is_file()
        assert configs['Adaptive']['router_sha256']==configs['Shuffle']['router_sha256']
        assert configs['Adaptive']['eta']==configs['Shuffle']['eta']
        assert configs['Adaptive']['counts']==configs['Shuffle']['counts']
    assert digest(R17/'weights/router.pt')==OLD_SHA
    rows,samples=dev_dataset() if dev is not None else formal_dataset()
    code=['src/timeb.py','src/checkb.py','src/bundle.py','src/dynamicb.py','src/dynamic21.py',
          'src/paths21.py','src/budget21.py','src/evalproto.py','env.sh','../R17/src/dynamic17.py',
          '../R16/src/model16.py','../R16/src/dynamic16.py','../R14C/src/paths14b.py',
          '../R10F/src/inference.py','../R10F/src/adapter/eval_libero.py']
    model_spec=dict(stage='dev' if dev is not None else 'formal',cases=list(cases),configs=configs,
        F5=F5,R17=OLD_SHA,noise=NOISE,inputs=canonical(rows),input_plan=digest(D/'plans/b1_dev.json') if dev is not None else B1_SHA,
        code={p:digest(D/p) for p in code},warmup=WARMUP,rounds=STEPS,seed=42,bootstrap=20000,
        wall='Synchronized B1, raw images and state through returned host commands. No simulator queue or hashes.',
        shuffle='Previously shuffled episode deck. Read first index inside timed request.',
        order='Rotate every two inputs and reverse on odd inputs. Each method receives each identical input once.',
        extra='target minus baseline in ms',ratio='mean baseline divided by mean target',
        interval='95% paired percentiles, resample entire input rounds')
    return model_spec,rows,samples,out


def key(row):
    return '/'.join(str(row[k]) for k in ('suite','task_id','episode'))


def draw(row,counts):
    payload=json.dumps([21042,key(row)],separators=(',',':')).encode()
    rng=np.random.Generator(np.random.PCG64(int(sha256(payload).hexdigest(),16)))
    return int(rng.permutation(np.repeat([39,42,45],counts))[0])


def check_samples(values,proto,row,j):
    """Recompute budget and original-slot path separately from the GPU code."""
    assert [v['case'] for v in values]==order(proto['cases'],j)
    assert len({tuple(v['inputs']) for v in values})==1 and values[0]['inputs'][-1]==NOISE
    ref=next(v for v in values if v['case']=='R17')
    uid,gate=ref['routing']['proposal'],ref['routing']['gate']
    assert 1<=uid<=20 and np.isfinite(gate)
    standard=uid if gate>0 else 0
    prev=0
    outputs={}
    for v in values:
        k=v['case']
        assert prev<=v['start_ns']<v['end_ns'] and v['ms']==(v['end_ns']-v['start_ns'])*1e-6
        prev=v['end_ns']
        if k=='F60':
            assert v['path_id']=='F60' and v['slots']==[list(range(30)),list(range(30))]
        elif k=='BS2-42':
            assert v['path_id']==1 and v['slots']==LOGICAL[1]
        else:
            assert v['router_input']==ref['router_input'] and v['routing']==ref['routing']
            cfg=proto['configs'][k]
            if k=='R17':
                budget=42
            else:
                eta=np.float32(cfg['eta'])
                f,m,s=np.asarray(v['q'],np.float32)
                adjusted=[m,f+eta,s-eta]
                assert np.isfinite(adjusted).all()
                adaptive=[42,39,45][np.argmax(adjusted)]
                assert adaptive==v['adaptive']
                budget=draw(row,cfg['counts']) if k=='Shuffle' else adaptive
            assert v['calls']==budget
            idx={39:uid+20,42:standard,45:uid+40}[budget]
            assert v['path_id']==idx and v['slots']==LOGICAL21[idx]
        assert sum(map(len,v['slots']))==v['calls']
        assert outputs.setdefault(v['path_id'],v['hashes'])==v['hashes']
    if 'Shuffle' in proto['cases']:
        byname={v['case']:v for v in values}
        assert byname['Adaptive']['q']==byname['Shuffle']['q']


def distribution(values):
    x=np.array(values,np.float64)
    assert len(x)>0 and np.isfinite(x).all()
    return dict(n=len(x),mean_ms=float(x.mean()),p50_ms=float(np.median(x)),p95_ms=float(np.percentile(x,95)))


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
    CASES=proto['cases']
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


def profiles(proto,g):
    """One FP32 F5 instance, three independent frozen implementations, all routes pinned before warm-up."""
    import torch
    import dynamic17,dynamic21
    from dynamic15 import as_static
    from dynamicb import Dynamic
    from checkb import certify
    from budget21 import Budget
    p=Dynamic('R17')
    models={}
    for case in proto['cases']:
        if case in STATIC:
            models[case]=as_static(p,case)
            continue
        if p.case!=case:p.switch(case)
        assert p.case==case
        certify(p,proto['stage'],g)
        if case=='R17':
            # Use the true R17 host dispatch. The fixed-budget monitor never runs in this timed path.
            q=dynamic17.Dynamic.__new__(dynamic17.Dynamic)
            q.__dict__=p.__dict__.copy()
            q.host={n:torch.empty(n,dtype=torch.long,pin_memory=True) for n in (1,4)}
            q.collection=False
        elif case=='R21':
            assert digest(D/'src/dynamic21.py')==digest(R21/'src/dynamic21.py')
            assert digest(D/'src/budget21.py')==digest(R21/'src/budget21.py')
            q=dynamic21.Dynamic.__new__(dynamic21.Dynamic)
            q.__dict__=p.__dict__.copy()
            q.budget=Budget(R21/'weights/router.pt',p.device)
            q.collection=False
        else:
            q=copy(p)
        models[case]=q
    for case,q in models.items():
        assert q.net is p.net and q.text is p.text
        assert q.active is None and q.force is None and q.timer is None
        q.trace_calls=False
        if case not in STATIC:assert q.case==case and q.collect and q.override is None
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in p.net.modules())
    return models


def round_record(path,proto,signature,row,j,g):
    d=read(path)
    r=d['record']
    assert canonical(r)==d['sha256'] and r['signature']==signature and r['round']==j
    assert r['input']==row and r['gpu']==g and r['uuid']==MAP[g]['visible']==r['load']['visible']
    assert r['load_round']<=j<r['load_round']+5
    assert 'A800' in r['device'] and r['load']['id']==g
    check_samples(r['samples'],proto,row,j)
    return r


def acquire(proto,rows,inputs,out,g):
    import torch
    from budget21 import deck
    from paths14b import DEFAULT_PROMPT
    from step0c import hext
    from adapter.eval_libero import format_views,to_libero_actions
    signature=canonical(proto)
    raw=out/'latency_raw'
    uuid=MAP[g]['visible']
    selection=dict(gpu=g,uuid=uuid,signature=signature)
    lock=raw/'device.json'
    if lock.exists() and read(lock)['gpu']!=g:
        print('Resume B1 on GPU',read(lock)['gpu'],flush=True)
        raise SystemExit(75)
    if lock.exists():assert selection==read(lock)
    folder=raw/str(g)
    def path(j):return folder/f'plain_{j:03d}.json'
    todo=[]
    for j,row in enumerate(rows):
        if path(j).exists():
            assert lock.exists()
            round_record(path(j),proto,signature,row,j,g)
        else:todo.append(j)
    if not todo:return
    if occupancy(g).get('available_mib',0)<10600:raise SystemExit(75)
    require(g)
    assert torch.cuda.device_count()==1 and 'A800' in torch.cuda.get_device_name()
    assert not torch.backends.cuda.matmul.allow_tf32
    models=profiles(proto,g)
    for example in inputs:
        models['R17'].text(DEFAULT_PROMPT.format(task=example[0][3]))
    if 'Shuffle' in models:
        counts=proto['configs']['Shuffle']['counts']
        decks=[deck(key(row),counts) for row in rows]
        assert all(int(array[0])==draw(row,counts) for array,row in zip(decks,rows,strict=True))
    session=str(time.time_ns())+'_'+str(os.getpid())

    @torch.inference_mode()
    def run(case,j):
        policy=models[case]
        data=inputs[j]
        torch.cuda.synchronize()
        start=clock()
        images=torch.stack([format_views((a,w)) for a,w,s,t in data])
        states=torch.as_tensor(np.stack([s for a,w,s,t in data]))
        prompts=[DEFAULT_PROMPT.format(task=t) for a,w,s,t in data]
        args=policy.inputs(images,states,prompts)
        if case=='Shuffle':policy.override=[int(decks[j][0])]
        result=policy.plan(args).cpu().numpy()
        commands=[to_libero_actions(x) for x in result]
        torch.cuda.synchronize()
        end=clock()
        assert not policy.calls and result.shape==(1,8,7) and np.isfinite(result).all()
        assert raw_sha(args[-1][0].cpu().numpy())==NOISE
        record=dict(case=case,start_ns=start,end_ns=end,ms=(end-start)*1e-6,inputs=[hext(x) for x in args],
                    hashes=dict(normalized=hext(policy.last_normalized),physical=raw_sha(result),command=raw_sha(commands)))
        if case in STATIC:
            slots=list(map(list,policy.path_key))
            idx=1 if case=='BS2-42' else 'F60'
        else:
            idx=policy.ids[0]
            slots=policy.batch_slots
            head=policy.routing(0)
            del head['h']
            record.update(routing=head,router_input=[hext(x) for x in (policy.features,policy.scores,policy.h)])
            if case!='R17':
                record.update(adaptive=policy.adaptive[0],q=[float(x[0]) for x in (policy.q39,policy.q42,policy.q45)])
                assert policy.tiers[0]==sum(map(len,slots))
        record.update(path_id=idx,slots=slots,calls=sum(map(len,slots)))
        return record

    def one(j):
        values=[run(case,j) for case in order(proto['cases'],j)]
        check_samples(values,proto,rows[j],j)
        return values

    warm_path=folder/f'{session}_warm.json'
    warm=[]
    for j in range(WARMUP):
        if j%5==0:print(now(),'B1 warm',j,g,flush=True)
        warm.append(one(j))
    atomic(warm_path,dict(**selection,session=session,rounds=warm))
    warm_sha=digest(warm_path)
    for j in todo:
        if j==todo[0] or j%5==0:
            load=occupancy(g)
            load_round=j
            print(now(),'B1 measured round',j,load,flush=True)
            if load.get('available_mib',0)<3000:raise SystemExit(75)
        values=one(j)
        r=dict(**selection,round=j,input=rows[j],samples=values,load=load,load_round=load_round,
               session=session,pid=os.getpid(),utc=now(),device=torch.cuda.get_device_name(),
               warm_sha256=warm_sha,peak_MiB=torch.cuda.max_memory_allocated()/2**20,free_MiB=torch.cuda.mem_get_info()[0]/2**20)
        atomic(lock,selection)
        atomic(path(j),dict(record=r,sha256=canonical(r)))


def summarize(proto,rows,out):
    raw=out/'latency_raw'
    selected=read(raw/'device.json')
    g=selected['gpu']
    uuid=MAP[g]['visible']
    sig=canonical(proto)
    assert selected==dict(gpu=g,uuid=uuid,signature=sig)
    folder=raw/str(g)
    samples={k:[] for k in proto['cases']}
    usage={k:Counter() for k in samples}
    files={}
    flat=[]
    for j,row in enumerate(rows):
        path=folder/f'plain_{j:03d}.json'
        r=round_record(path,proto,sig,row,j,g)
        warm_path=folder/f"{r['session']}_warm.json"
        if warm_path.name not in files:
            w=read(warm_path)
            assert all(w[k]==v for k,v in selected.items()) and w['session']==r['session']
            assert len(w['rounds'])==WARMUP
            for i,v in enumerate(w['rounds']):check_samples(v,proto,rows[i],i)
            files[warm_path.name]=digest(warm_path)
        assert files[warm_path.name]==r['warm_sha256']
        files[path.name]=digest(path)
        load=r['load']
        for pos,v in enumerate(r['samples']):
            case=v['case']
            usage[case][str(v['calls'])]+=1
            samples[case].append(v['ms'])
            h=v.get('routing',{})
            flat.append(dict(round=j,position=pos,case=case,gpu=g,uuid=uuid,session=r['session'],
                    suite=row['suite'],task_id=row['task_id'],episode=row.get('episode',''),
                    root_key=row.get('root_key',''),root_index=row.get('root_index',''),slot=row['slot'],wave=row['wave'],
                    input_sha256=row['input_sha256'],noise_sha256=v['inputs'][-1],
                    start_ns=v['start_ns'],end_ns=v['end_ns'],ms=v['ms'],path_id=v['path_id'],
                    proposal=h.get('proposal',''),gate=h.get('gate',''),calls=v['calls'],slots=str(v['slots']),
                    command_sha256=v['hashes']['command'],load_round=r['load_round'],
                    utilization=load['util_percent'],used_mib=load['used_mib'],available_mib=load['available_mib'],
                    other_pids=' '.join(str(p) for p in load['pids'] if p!=r['pid'])))
    cases,extra,paired=intervals(samples,proto)
    table=csv_bytes([dict(case=k,n=v['n'],mean_ms=v['mean_ms'],p50_ms=v['p50_ms'],p95_ms=v['p95_ms'],
                         lower_ms=v['mean_ci95_ms'][0],upper_ms=v['mean_ci95_ms'][1]) for k,v in cases.items()])
    tables={'b1_summary.csv':table,'b1_paired.csv':paired,'b1_samples.csv':csv_bytes(flat)}
    got=dict(status='PASS',**selected,protocol=proto,cases=cases,extra=extra,budgets=usage,files=files,
             tables={k:sha256(v).hexdigest() for k,v in tables.items()})
    return got,tables


def audit_raw(out,got):
    """Second implementation reconstructs every estimate from the raw wall-clock endpoints."""
    folder=out/'latency_raw'/str(got['gpu'])
    policies=got['protocol']['cases']
    times={k:[] for k in policies}
    for j in range(120):
        record=read(folder/f'plain_{j:03d}.json')['record']
        seq=[x['case'] for x in record['samples']]
        assert len(seq)==len(set(seq))==len(policies) and set(seq)==set(policies)
        if j%2:assert seq==previous[::-1]
        previous=seq
        for x in record['samples']:
            times[x['case']].append((x['end_ns']-x['start_ns'])/1_000_000.)
    ix=np.random.default_rng(42).choice(120,(20000,120),replace=True)
    boot={k:np.asarray(t)[ix].sum(1)/120 for k,t in times.items()}
    def close(a,b):np.testing.assert_allclose(a,b,rtol=1.e-11,atol=1.e-10)
    def pct(x):return np.percentile(x,[2.5,97.5])
    for k,values in times.items():
        row=got['cases'][k]
        assert row['n']==120
        close([row['mean_ms'],row['p50_ms'],row['p95_ms']],[sum(values)/120,np.median(values),np.quantile(values,.95)])
        close(row['mean_ci95_ms'],pct(boot[k]))
        for other,v in times.items():
            if k==other:continue
            pair=got['extra'][k][other]
            diff=np.array(values)-np.array(v)
            close(pair['paired_ms'],diff)
            close([pair['mean_ms'],pair['ratio']],[diff.mean(),sum(v)/sum(values)])
            close(pair['mean_ci95_ms'],pct(boot[k]-boot[other]))
            close(pair['ratio_ci95'],pct(boot[other]/boot[k]))


def timing(dev,verify_only):
    proto,rows,inputs,out=protocol(dev)
    result=out/'latency.json'
    if not verify_only:
        out.mkdir(parents=True,exist_ok=True)
        with (out/'timing.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            atomic(out/'timing_protocol.json',dict(spec=proto,signature=canonical(proto)))
            if not result.exists():
                acquire(proto,rows,inputs,out,int(os.environ['R08_GPU']))
                got,tables=summarize(proto,rows,out)
                audit_raw(out,got)
                for name,content in tables.items():atomic(out/name,content,raw=True)
                atomic(result,got)
    assert read(out/'timing_protocol.json')==dict(spec=proto,signature=canonical(proto))
    expected,tables=summarize(proto,rows,out)
    got=read(result)
    assert got==expected
    assert all((out/name).read_bytes()==data for name,data in tables.items())
    audit_raw(out,got)
    print('B1 verified',result,got['cases'],flush=True)
    return got


def cli():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--capture-dev',action='store_true')
    group.add_argument('--prepare-dev',action='store_true')
    group.add_argument('--check-dev-inputs',action='store_true')
    group.add_argument('--dev',nargs='+',metavar='CANDIDATE')
    parser.add_argument('--part',type=int,default=0)
    parser.add_argument('--parts',type=int,default=1)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if args.prepare_dev:
        entries,lock=dev_entries()
        atomic(D/'plans/b1_dev.json',lock)
        print('Locked dev input identities',len(entries),lock['signature'])
    elif args.capture_dev:
        capture_dev(args.part,args.parts)
    elif args.check_dev_inputs:
        print('Verified dev inputs',len(dev_dataset()[0]))
    else:
        timing(args.dev,args.verify)


if __name__=='__main__':
    cli()
