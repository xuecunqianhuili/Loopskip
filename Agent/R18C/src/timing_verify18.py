"""CPU, read-only. Rebuild timing statistics directly from per-round clock endpoints."""
from collections import Counter,defaultdict
import csv, hashlib, itertools, json, math
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parents[1]
assert D.name=='R18C' and __debug__
RES=D/'results'
CASES=['F150','P90-B','BS5-90','F60','P42','BS2-42','R17','R18C']
BLOCKS=[()]+list(itertools.combinations(range(1,7),3))
ROUTER='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
DEPLOY='a9c8df79dd8c4d0f9296de41c3217e32b20e9529daf7585f9e82ae3487318281'
def load(file):
    return json.loads(file.read_bytes())
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def canonical(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def records(file):
    with file.open(newline='') as f:return list(csv.DictReader(f))
def close(a,b):
    np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=1e-10,rtol=1e-11)
def equal(row,**values):
    for k,v in values.items():assert row[k]==str(v),(k,row[k],v)
def check_switch(items):
    old,trial=items['R17'],items['R18C']
    if old['hashes']['features']==trial['hashes']['features']:
        assert old['routing']==trial['routing']
        for h in ('scores','hidden'):assert old['hashes'][h]==trial['hashes'][h]
    for z in [old,trial]:
        rec=z['routing']
        assert all(math.isfinite(rec[k]) for k in ('score','gap','gate')) and rec['gap']>=0
        assert 0<rec['proposal']<21
        assert z['path_id']==(rec['proposal'] if rec['gate']>0 else 0)
    assert items['P42']['path_id']==items['P90-B']['path_id']==0 and items['BS2-42']['path_id']==items['BS5-90']['path_id']==1
    for name,s in items.items():
        assert s['calls']==sum(map(len,s['slots']))
        if name in ('F150','F60'):
            n=int(name[1:])//30
            assert s['U'] is None and s['slots']==[list(range(30))]*n and s['path_id']==name
        else:
            blocks=BLOCKS[s['path_id']]
            assert s['U']==list(blocks)
            moved={b+2 for b in blocks}
            first=[v for v in range(30) if v<3 or v>=21 or v in moved]
            last=[v for v in range(30) if v not in moved]
            if name in ('R18C','P90-B','BS5-90'):
                d12=[v for v in range(30) if v<3 or v>=21]
                third=sorted(d12+[v+8 for v in blocks])
                fourth=[v for v in range(30) if (v<3 or v>=9) and v-8 not in blocks]
                assert s['slots']==[d12,d12,third,fourth,list(range(30))] and s['calls']==90
            else:assert [first,last]==s['slots'] and s['calls']==42
        if name in ('R17','R18C') and s['path_id']<=1:
            ref=items[(('P90-B','BS5-90') if name=='R18C' else ('P42','BS2-42'))[s['path_id']]]
            assert all(s['hashes'][key]==ref['hashes'][key] for key in ('physical','command','normalized'))
            if 'velocities' in s:
                assert s['velocities']==ref['velocities'] and s['states']==ref['states']

def replay_modules(s):
    """Use actual timestamps, including empty core intervals, and ignore overlap across clock domains."""
    m={}
    for k,start,end in s['cpu_ns']:
        assert s['start_ns']<=start<=end<=s['end_ns'] and ('host',k) not in m
        m['host',k]=(end-start)/1e6
    stream=s['cuda_ms']
    dt=np.diff(np.array([0.]+[x[1] for x in stream]))
    assert np.isfinite(dt).all() and np.min(dt)>=0
    for (name,_),val in zip(stream,dt,strict=True):
        assert ('stream',name) not in m
        m['stream',name]=val
    assert all(('host',k) in m for k in ('input','lookup','text_stack','noise_draw','gripper','final_sync'))
    assert all(('stream',k) in m for k in ('vae','vision_prefill','scheduler','inverse_minmax','return_cpu'))
    if s['case'] in ('R17','R18C'):
        assert ('host','path_dispatch') in m and ('host','path_host_wait') in m
        m['aggregate','route_ms']=sum(m['stream',k] for k in ['pool','normalize','selector','gate','path_copy','dispatch'])
    assert len(s['states'])==len(s['velocities'])==len(s['slots'])
    assert s['states'][-1]==s['hashes']['normalized']
    for i in range(1,len(s['slots'])+1):
        assert ('stream',f'{i}.update') in m
        m['aggregate',f'action_step_{i}']=sum(dt[k] for k,(name,_) in enumerate(stream) if name.partition('.')[0]==str(i))
        for loop in range(1,5):m.setdefault(('stream',f'{i}.core{loop}'),0.)
    return m

def check_table(table,times):
    assert int(table['n'])==len(times)==120
    close([table['mean_ms'],table['p50_ms'],table['p95_ms']],
          [math.fsum(times)/len(times),np.median(times),np.quantile(times,.95)])

def check_modules(modules,table):
    rows={(q['case'],q['source'],q['module']):q for q in table}
    assert len(rows)==len(table)
    for name,data in modules.items():
        assert len(data)==120
        for source,k in set().union(*(r.keys() for r in data)):
            values=np.array([d.get((source,k),0) for d in data])
            q=rows.pop((name,source,k))
            check_table(q,values)
            assert int(q['executed'])==np.count_nonzero(values)
    assert not rows,rows

def statistics(info,matrix):
    assert matrix.shape==(120,8) and np.isfinite(matrix).all() and (matrix>0).all()
    rng=np.random.default_rng(42)
    rows=rng.choice(120,(20000,120),replace=True)
    boot=np.array([matrix[:,i][rows].mean(axis=1) for i in range(8)]).T
    def ci(t):return np.percentile(t,[2.5,97.5])
    summary=records(RES/'b1_summary.csv')
    assert sorted(q['case'] for q in summary)==sorted(CASES)
    for q in summary:
        idx=CASES.index(q['case']);t=matrix[:,idx];got=info['cases'][q['case']]
        for a in (q,got):check_table(a,t)
        close([q['lower_mean_ms'],q['upper_mean_ms']],ci(boot[:,idx]))
        close(got['mean_ci95_ms'],ci(boot[:,idx]))
    pairs=records(RES/'b1_paired.csv')
    assert len(pairs)==7 and {(q['target'],q['baseline']) for q in pairs}=={('R18C','F150'),('R18C','BS5-90'),('R18C','P90-B'),('R17','F60'),('R17','P42'),('R17','BS2-42'),('R17','F150')}
    for q in pairs:
        equal(q,n=120)
        i=CASES.index(q['baseline']);idx=CASES.index(q['target']);x=matrix[:,i];y=matrix[:,idx];diff=y-x
        detail=info['extra'][q['target']+'_'+q['baseline']]
        close([q['saved_ms'],q['saved_pct']],[-diff.mean(),100*(1-y.mean()/x.mean())])
        close([q['saved_pct_low'],q['saved_pct_high']],ci(100*(1-boot[:,idx]/boot[:,i])))
        check_table(detail,diff)
        close(detail['paired_ms'],diff)
        close([q['target_ms'],q['baseline_ms'],q['target_minus_baseline_ms'],q['median_extra_ms']],
              [y.mean(),x.mean(),diff.mean(),np.median(diff)])
        close([q['baseline_over_target'],detail['ratio']],[x.sum()/y.sum()]*2)
        interval=ci(diff[rows].mean(1));ratio_ci=ci(boot[:,i]/boot[:,idx])
        close([q['lower_ms'],q['upper_ms']],interval)
        close(detail['mean_ci95_ms'],interval)
        close([q['ratio_lower'],q['ratio_upper']],ratio_ci)
        close(detail['ratio_ci95'],ratio_ci)

def check_inputs(info):
    proto=info['protocol']
    assert canonical(proto)==info['signature']
    assert digest(D/'src/latency18.py')==proto['source']
    assert digest(D/'plans/b1.json')==proto['lock_sha256']
    lock=load(D/'plans/b1.json')
    cfg=lock['spec']
    assert lock['signature']==canonical(cfg)
    for k,v in [('rounds',120),('warmup',20),('seed',42),('bootstrap',20000),('cases',CASES)]:
        assert proto[k]==cfg[k]==v
    assert cfg['r17_deployment']==DEPLOY==digest(D.parent/'R17/plans/deployment.json')
    assert cfg['r17_router']==ROUTER==digest(D.parent/'R17/weights/router.pt')==digest(D/'weights/router.pt')
    for k,v in proto['original'].items():assert digest(D.parent/'R17'/k)==v
    deployed=proto['deployment']
    assert deployed['case']=='R18C-N5-90' and deployed['router_sha256']==ROUTER and deployed['model_sha256']==cfg['model']
    assert not deployed['smoke'] and deployed['noise_sha256']==cfg['noise']
    assert canonical({k:v for k,v in deployed.items() if k!='signature_sha256'})==deployed['signature_sha256']
    origin=D.parent/'R14C/checks/bench/observations.json'
    assert digest(origin)==cfg['observations']==proto['inputs']
    orig=load(origin)['b1']
    assert len(orig)==len(cfg['inputs'])==120
    for j,(obs,ref) in enumerate(zip(cfg['inputs'],orig,strict=True)):
        assert obs['round']==j and all(ref[k]==v for k,v in obs.items() if k!='order')
        assert set(obs['order'])==set(CASES) and len(obs['order'])==8
        if j%2:assert cfg['inputs'][j-1]['order']==obs['order'][::-1]
    for pos in range(8):
        assert Counter(t['order'][pos] for t in cfg['inputs'])==dict.fromkeys(CASES,15)
    return cfg

def verify():
    info=load(RES/'latency.json');assert info['status']=='PASS'
    raw=RES/'latency_raw';cfg=check_inputs(info)
    selected=load(raw/'selected.json')
    assert selected=={k:info[k] for k in ('gpu','uuid','signature')}
    root=raw/str(info['gpu'])
    for name,key in [('b1_samples','samples'),('b1_paired','paired'),('b1_summary','summary'),('module_latency','module')]:
        assert digest(RES/f'{name}.csv')==info[key+'_sha256']
    flat=records(RES/'b1_samples.csv')
    indexed={(int(t['round']),t['case']):t for t in flat}
    assert len(indexed)==len(flat)==960
    warms=set();files=set()
    matrix=np.empty((120,8),dtype=float)
    modules=defaultdict(list)
    paths=defaultdict(Counter)
    for j,inp in enumerate(cfg['inputs']):
        control={}
        for phase in ('plain','replay'):
            path=root/f'{phase}_{j:03d}.json'
            rawdata=load(path);r=rawdata['record']
            assert digest(path)==info['files'][path.name] and canonical(r)==rawdata['sha256']
            files.add(path.name)
            assert r['j']==j and r['phase']==phase and r['signature']==info['signature']
            assert r['uuid']==r['load']['visible']==info['uuid'] and 'A800' in r['device']
            assert 0<=j-r['load_round']<=4 and r['load']['id']==info['gpu']
            assert r['input']==inp['input_sha256'] and all(inp[k]==r['input_key'][k] for k in ['wave','slot','suite','task_id','episode'])
            warmfile=root/(r['session']+'_'+phase+'_warm.json')
            assert r['warm_sha256']==info['files'][warmfile.name]==digest(warmfile)
            if warmfile.name not in warms:
                warm=load(warmfile)
                assert warm['signature']==r['signature'] and warm['phase']==phase and warm['uuid']==r['uuid']
                assert len(warm['rounds'])==20
                for i,batch in enumerate(warm['rounds']):
                    assert [s['case'] for s in batch]==cfg['inputs'][i]['order']
                    check_switch({s['case']:s for s in batch})
                warms.add(warmfile.name)
            assert [s['case'] for s in r['samples']]==inp['order']
            assert len({tuple(s['args_sha256']) for s in r['samples']})==1
            check_switch({s['case']:s for s in r['samples']})
            previous=0
            for pos,s in enumerate(r['samples']):
                name=s['case']
                assert previous<=s['start_ns']<s['end_ns']
                previous=s['end_ns']
                elapsed=(previous-s['start_ns'])/1e6;close(elapsed,s['ms'])
                assert s['args_sha256'][-1]==cfg['noise']
                if phase=='plain':
                    assert not any(k in s for k in ['cpu_ns','cuda_ms','velocities','states'])
                    control[name]=s
                    matrix[j,CASES.index(name)]=elapsed
                    if name in ('R17','R18C'):paths[name][str(s['path_id'])]+=1
                    q=indexed.pop((j,name))
                    equal(q,uuid=r['uuid'],gpu=info['gpu'],position=pos,**r['input_key'],input_sha256=r['input'],
                          start_ns=s['start_ns'],end_ns=s['end_ns'],calls=s['calls'],path_id=s['path_id'],
                          command_sha256=s['hashes']['command'],noise_sha256=cfg['noise'],
                          util_percent=r['load']['util_percent'],used_mib=r['load']['used_mib'])
                    close(q['ms'],elapsed)
                    if 'routing' in s:equal(q,**s['routing'],accepted=int(s['routing']['gate']>0))
                else:
                    assert all(control[name].get(k)==s.get(k) for k in ('args_sha256','hashes','path_id','routing'))
                    modules[name].append(replay_modules(s))
    assert not indexed and paths==info['path_counts'] and files|warms==set(info['files'])
    assert set(modules)==set(CASES)
    check_modules(modules,records(RES/'module_latency.csv'))
    statistics(info,matrix)
    return dict(status='PASS',rounds=120,cases=CASES,warmup=20,bootstrap=20000,seed=42,
                signature=info['signature'],uuid=info['uuid'],module_rows=len(records(RES/'module_latency.csv')),
                summary_sha256=digest(RES/'latency.json'))

if __name__=='__main__':print(verify())
