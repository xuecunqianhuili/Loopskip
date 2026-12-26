"""Read immutable R17 rollouts and reconstruct all paired terminal labels.

No test archive or historical observations are opened. All joins use the blind
proposal manifest. The fixed 123 outcomes have their own diagnostic table.
"""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter
import json,re,sys
import numpy as np
from learnio17 import (ROOT,SUITES,NROOTS,sha,hashobj,digest,read,hashes,encode,save_npz,
                      arrays,atomic,csv_bytes,read_rule,weights,locked,verify)

HEX=re.compile('[a-f0-9]{64}')
MASKS=[()]+list(combinations(range(1,7),3))
LABELS={0:'P42',**{i:''.join(map(str,m)) for i,m in enumerate(MASKS) if i}}
NOISE='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
KEYS=['slot','step','remaining','state','input_sha256','rgb_sha256','proprio_sha256','cameras','noise_sha256']
EQUAL=KEYS+['action_sha256','raw_plan_sha256','normalized_sha256','id','steps_slots']
PLAN_FILES=['plans/roots.jsonl','plans/anchors.jsonl','plans/branches.jsonl','checks/disjoint.json',
            'checks/collection.json','checks/mothers.json','checks/branches.json','plans/fit_rule.json','src/labels17.py','src/learnio17.py']


def lines(name):return [json.loads(s) for s in Path('plans/'+name+'.jsonl').read_bytes().splitlines()]


def slots(mask):
    early={b+2 for b in MASKS[mask]}
    return [sorted((set(range(30))-set(range(3,21)))|early),sorted(set(range(30))-early)]


def asbytes(x):return np.asarray(x,dtype='<f4').tobytes()


def anchor_indices(key,n):
    assert n>0
    k=min(n,3)
    result=[]
    for j in range(k):
        lo=j*n//k
        hi=(j+1)*n//k
        result.append(lo+int(hashobj([17043,key,j]),16)%(hi-lo))
    return result


def check_roots(roots):
    assert len(roots)==2560 and len({r['root_key'] for r in roots})==len(roots)
    seen=defaultdict(set)
    checks=defaultdict(dict)
    for i,r in enumerate(roots):
        suite,tid,s,slot,k=(r[x] for x in ('suite','task_id','split','slot','root_index'))
        assert s in NROOTS and suite in SUITES and 0<=tid<10 and slot==i%4
        assert (suite,tid,s)==tuple(roots[i-slot][x] for x in ('suite','task_id','split'))
        assert r['limit']==(700 if suite=='libero_10' else 400)
        assert HEX.fullmatch(r['stable_sha256'])
        assert r['root_key']==hashobj([17042,s,suite,tid,k,r['attempt']])
        assert r['seed']==int(r['root_key'][:8],16) and slot==k%4
        assert r['stable_sha256'] not in seen[suite,tid]
        seen[suite,tid].add(r['stable_sha256'])
        assert (suite,tid,s,k) not in checks[suite,tid]
        checks[suite,tid][suite,tid,s,k]=r['root_key']
    nulls=set()
    for t in SUITES:
        for tid in range(10):
            task=checks[t,tid]
            assert set(task)=={(t,tid,s,k) for s in NROOTS for k in range(NROOTS[s])}
            got=[(int(hashobj([17044,key]),16),key) for key in task.values()]
            nulls.update({key for v,key in got if v%100==0} or {min(got)[1]})
    return nulls


def check_time(x):assert np.isfinite(x) and x>=0


def validate_row(row,root,first,begin):
    limit=root['limit'];plans=row['plans'];n=row['steps']
    assert row['slot']==root['slot'] and row['root_key']==root['root_key']
    assert type(n)==int and row['start']==begin and 0<=begin<n<=limit
    assert type(row['success']) is bool and HEX.fullmatch(row['end_state'])
    assert row['terminal']==('success' if row['success'] else 'timeout')
    assert row['success'] or n==limit
    assert len(plans)==(n-begin+7)//8 and len(row['commands'])==n-begin
    for k in ('reset_s','episode_s','planning_s'):check_time(row[k])
    for j,p in enumerate(plans):
        assert p['step']==begin+8*j and p['step']<limit
        assert p['slot']==row['slot'] and p['remaining']==limit-p['step']
        assert len(p['cameras'])==2 and all(HEX.fullmatch(h) for h in p['cameras'])
        for h in ('raw_plan_sha256','normalized_sha256','proprio_sha256','rgb_sha256'):assert HEX.fullmatch(p[h])
        assert p['noise_sha256']==NOISE and HEX.fullmatch(p['input_sha256']) and HEX.fullmatch(p['state'])
        action=np.asarray(p['action'],dtype='<f4')
        assert action.shape==(8,7) and np.isfinite(action).all()
        assert np.isin(action[:,-1],[-1.,0.,1.]).all()
        assert p['action_sha256']==sha(action.tobytes())
        assert p['id']==(first if j==0 else 0) and p['steps_slots']==slots(p['id'])
        assert sum(map(len,p['steps_slots']))==42 and len(p['steps_slots'][1]) in (27,30)
        check_time(p['ms'])
    executed=np.asarray([p['action'] for p in plans],dtype='<f4').reshape(-1,7)[:n-begin]
    assert executed.tobytes()==asbytes(row['commands'])
    assert executed.shape==np.shape(row['commands'])


def dispatch(rows):
    for j in range(max(len(r['plans']) for r in rows)):
        chosen=[r['plans'][j] for r in rows if j<len(r['plans'])]
        b=[set(MASKS[t['id']]) for t in chosen]
        phys=42+len(set.union(*b))-len(set.intersection(*b))
        actual=[sorted(set.union(*(set(x['steps_slots'][i]) for x in chosen))) for i in range(2)]
        assert 42<=phys==sum(map(len,actual))<=48
        for p in chosen:
            assert p['batch_slots']==actual and p['physical_calls']==phys
            assert p['active']==[x['slot'] for x in chosen]


def terminal(f,r,j,kind,key,elapsed):
    return dict(wave=r['wave'],slot=r['slot'],root_key=r['root_key'],j=j,kind=kind,key=key,
        start=f['start'],steps=f['steps'],remaining=r['limit']-f['start'],suffix_steps=f['steps']-f['start'],
        requests=len(f['plans']),first_id=f['plans'][0]['id'],first_action=f['plans'][0]['action_sha256'],
        terminal=f['terminal'],success=int(f['success']),wave_elapsed_s=elapsed,
        **{k:f[k] for k in ('reset_s','episode_s','planning_s')},split=r['split'],suite=r['suite'],task_id=r['task_id'])


def load(path,signature,w,j,kind,files):
    x=read(path)
    assert x['signature']==signature and (x['wave'],x['j'],x['kind'])==(w,j,kind),path
    assert hashobj(x['rows'])==x['sha256']
    cert='checks/collection_gpu%d.json'%x['gpu']
    z=read(cert)
    assert digest(cert)==x['cert'] and z['status']=='PASS' and z['uuid']==x['device']
    assert z['gate']==digest('checks/model_step0.json')
    files[path]=digest(path)
    check_time(x['elapsed_s'])
    return x


def data(path,d,readonly):
    if not readonly:save_npz(path,d)
    actual=arrays(path)
    assert set(actual)==set(d)
    for k,v in d.items():assert actual[k].dtype==v.dtype and np.array_equal(actual[k],v),k


def tab(path,rows,readonly):
    b=csv_bytes(rows)
    if not readonly:atomic(path,b)
    assert Path(path).read_bytes()==b


def count(rows,ref):
    y=[r[ref]-r['R0'] for r in rows]
    n=len(rows)
    return dict(roots=len({r['root_key'] for r in rows}),anchors=n,
        rescues=y.count(1),new_failures=y.count(-1),
        both_success=sum(r[ref]==r['R0']==1 for r in rows),both_fail=sum(r[ref]==r['R0']==0 for r in rows),
        nonzero_roots=len({r['root_key'] for r in rows if r[ref]!=r['R0']}),
        rescue_roots=len({r['root_key'] for r in rows if r[ref]>r['R0']}),
        failure_roots=len({r['root_key'] for r in rows if r[ref]<r['R0']}))


def audit(only=False):
    t0=perf_counter()
    assert weights()['protocol']['noise_sha256']==NOISE
    read_rule()
    c=read('checks/collection.json')
    signature=c['signature']
    assert c['status']=='PASS' and hashobj(c['spec'])==signature
    verify(c['spec']['files'])
    disjoint=read('checks/disjoint.json')
    assert disjoint['status']=='PASS' and disjoint['roots_sha256']==digest('plans/roots.jsonl')
    manifest=read('checks/mothers.json')
    assert manifest['signature']==signature and manifest['status']=='PASS'
    assert manifest['roots']==2560 and len(manifest['records'])==640
    assert digest('plans/anchors.jsonl')==manifest['anchors_sha256']
    assert digest('plans/branches.jsonl')==manifest['branches_sha256']
    completed=read('checks/branches.json')
    assert completed['status']=='PASS' and completed['signature']==signature
    assert completed['mothers']==digest('checks/mothers.json')
    roots=lines('roots')
    nulls=check_roots(roots)
    amap=lines('anchors');bmap=lines('branches')
    a={(a['root_key'],a['j']):a for a in amap}
    b={(b['root_key'],b['j'],b['kind']):b for b in bmap}
    assert manifest['anchors']==len(a)==len(amap) and manifest['branches']==len(b)==len(bmap)==len(set(r['key'] for r in bmap))
    files={};joined=[];hidden=[];mothers=[];branches=[]
    verified_null=set()
    for w in range(640):
        wave=roots[w*4:w*4+4]
        for sr in wave:sr['wave']=w
        path=f'collection/mother/{w:04d}.json'
        m=load(path,signature,w,-1,'mother',files)
        assert files[path]==manifest['records'][w]
        assert [r['slot'] for r in m['rows']]==list(range(4))
        expected=defaultdict(dict);by_slot={};pairs={}
        for r,mom in zip(wave,m['rows'],strict=True):
            s,key=r['slot'],r['root_key'];by_slot[s]=mom
            validate_row(mom,r,0,0)
            mothers.append(dict(**terminal(mom,r,-1,'mother',key,m['elapsed_s']),source=path))
            for pl in mom['plans']:
                assert pl['proposal'] in range(1,21)
                v=np.array([pl['score'],pl['gap'],pl['gate'],*pl['h']])
                assert v.shape==(67,) and np.isfinite(v).all() and v[1]>=0
                assert np.array_equal(v,v.astype(np.float32)),('proposal precision',key)
            indices=anchor_indices(key,len(mom['plans']))
            replay=int(hashobj([17045,key]),16)%len(indices) if key in nulls else None
            for j,ii in enumerate(indices):
                p=mom['plans'][ii];step=p['step'];proposal=p['proposal']
                sa=a.pop((key,j))
                assert [sa[k] for k in ('slot','wave','step','proposal')]==[s,w,step,proposal]
                kinds={'u':proposal}
                if r['split']=='dev' and proposal!=1:kinds['123']=1
                if j==replay:kinds['null']=0
                for kind,uid in kinds.items():
                    plan=b.pop((key,j,kind))
                    assert [plan[k] for k in ('slot','wave','step','id')]==[s,w,step,uid]
                    assert plan['key']==hashobj([key,step,uid,'P42',signature])
                    expected[j,kind][s]=(r,plan,ii)
                pairs[s,j]=dict(root_key=key,suite=r['suite'],task_id=r['task_id'],root_index=r['root_index'],
                    split=r['split'],wave=w,slot=s,j=j,k=len(indices),step=step,T=len(mom['plans']),limit=r['limit'],
                    q=1./(40*NROOTS[r['split']]*len(indices)),u=proposal,mask=LABELS[proposal],score=p['score'],
                    gap=p['gap'],gate=p['gate'],state=p['state'],input_sha256=p['input_sha256'],noise=p['noise_sha256'],
                    R0=int(mom['success']),steps0=mom['steps'],terminal0=mom['terminal'],action0=p['action_sha256'],
                    mother=path,branch_key='',branch='',R=-1,steps=0,terminal='',action='',identical_first=False,
                    key123='',branch123='',R123=-1,steps123=-1,terminal123='',action123='',reuse123=False,
                    null_key='',null_source='',null_equal=False)
                hidden.append(p['h'])
        dispatch(m['rows'])
        for (j,kind),slots_map in sorted(expected.items()):
            bf=f'collection/branch/{w:04d}_{j}_{kind}.json'
            x=load(bf,signature,w,j,kind,files)
            assert [v['slot'] for v in x['rows']]==sorted(slots_map)
            for child in x['rows']:
                s=child['slot'];r,plan,i=slots_map[s];mom=by_slot[s]
                p=mom['plans'][i];first=child['plans'][0]
                validate_row(child,r,plan['id'],p['step'])
                assert all(p[k]==first[k] for k in KEYS),(bf,s,'anchor drift')
                rec=pairs[s,j]
                branches.append(dict(**terminal(child,r,j,kind,plan['key'],x['elapsed_s']),source=bf))
                if kind=='null':
                    assert r['root_key'] not in verified_null
                    assert [child[k] for k in ('steps','success','terminal','end_state')]==[mom[k] for k in ('steps','success','terminal','end_state')]
                    assert asbytes(child['commands'])==asbytes(mom['commands'][p['step']:])
                    for left,right in zip(child['plans'],mom['plans'][i:],strict=True):
                        assert all(left[k]==right[k] for k in EQUAL),(bf,s,left['step'])
                    rec.update(null_key=plan['key'],null_source=bf,null_equal=True)
                    verified_null.add(r['root_key'])
                elif kind=='u':
                    rec.update(branch_key=plan['key'],branch=bf,R=int(child['success']),steps=child['steps'],
                               terminal=child['terminal'],action=first['action_sha256'],
                               identical_first=first['action_sha256']==p['action_sha256'])
                else:
                    assert kind=='123' and r['split']=='dev' and p['proposal']!=1
                    rec.update(key123=plan['key'],branch123=bf,R123=int(child['success']),steps123=child['steps'],
                               terminal123=child['terminal'],action123=first['action_sha256'])
            dispatch(x['rows'])
        for rec in pairs.values():
            assert rec['R'] in (0,1)
            rec['y']=rec['R']-rec['R0']
            if rec['split']=='dev':
                if rec['u']==1:
                    assert not rec['key123']
                    rec.update(key123=rec['branch_key'],branch123=rec['branch'],R123=rec['R'],steps123=rec['steps'],
                               terminal123=rec['terminal'],action123=rec['action'],reuse123=True)
                assert rec['R123'] in (0,1)
                rec['y123']=rec['R123']-rec['R0']
            else:rec['y123']=''
            joined.append(rec)
        if (w+1)%40==0:print('Terminal audit',w+1,len(joined),len(branches),flush=True)
    assert not a and not b and verified_null==nulls and len(mothers)==2560
    assert len(branches)==len(bmap) and len(hidden)==len(joined)==len(amap)
    assert {str(p) for k in ('mother','branch') for p in Path('collection',k).glob('[0-9]*.json')}==set(files)
    assert completed['files']=={Path(k).name:v for k,v in files.items() if '/branch/' in k}
    meta={}
    rows=[]
    for split in ('train','dev'):
        sub=[r for r in joined if r['split']==split]
        assert len(sub)<=40*NROOTS[split]*3 and abs(sum(r['q'] for r in sub)-1)<1.e-12
        for ref in (['R','R123'] if split=='dev' else ['R']):
            cnt=count(sub,ref)
            assert cnt['roots']==40*NROOTS[split]
            assert sum(cnt[k] for k in ('rescues','new_failures','both_success','both_fail'))==len(sub)
            group=split if ref=='R' else 'dev123'
            meta[group]=cnt
            for suite in SUITES:
                for task in range(10):
                    for uid in ([1] if ref=='R123' else range(1,21)):
                        part=[r for r in sub if r['suite']==suite and r['task_id']==task and (ref=='R123' or r['u']==uid)]
                        rows.append(dict(split=group,suite=suite,task_id=task,id=uid,mask=LABELS[uid],**count(part,ref)))
    for name,items in [('mother_index',mothers),('branch_index',branches),('labels',joined),('label_stats',rows)]:
        tab('results/'+name+'.csv',items,only)
    d={k:np.asarray([r[k] for r in joined]) for k in
       ('root_key','split','suite','task_id','slot','wave','j','step','k','q','u','R0','R','y','branch_key')}
    d.update(h=np.asarray(hidden,np.float32),**{k:np.asarray([r[k] for r in joined],np.float32) for k in ('score','gap','gate')})
    data('results/labels.npz',d,only)
    extra={k:np.asarray([r[k] for r in joined if r['split']=='dev']) for k in ('branch_key','key123','R123','y123','reuse123')}
    data('results/dev_123.npz',extra,only)
    results=hashes(['results/'+k for k in ('mother_index.csv','branch_index.csv','labels.csv','label_stats.csv','labels.npz','dev_123.npz')])
    counts=dict(main=len(joined),branches=len(branches),null_roots=len(nulls),total_roots=len(mothers),
                extra_123=sum(r['kind']=='123' for r in branches),reused_123=sum(r['reuse123'] for r in joined),
                suffix_steps=sum(r['suffix_steps'] for r in branches),mother_steps=sum(r['steps'] for r in mothers),
                identical_first=sum(r['identical_first'] for r in joined),**meta)
    assert counts['extra_123']+counts['reused_123']==counts['dev']['anchors']
    proof=dict(status='PASS',collection_signature=signature,raw=files,source=hashes(PLAN_FILES),files=results,**counts)
    proof['signature']=hashobj(proof)
    data_json=encode(proof)+b'\n'
    if not only:atomic('checks/labels.json',data_json)
    assert Path('checks/labels.json').read_bytes()==data_json
    print('All raw terminals and interventions verified',counts,'seconds',round(perf_counter()-t0,3),flush=True)


if __name__=='__main__':
    assert sys.argv[1:] in ([],['--readonly'])
    if sys.argv[1:]:audit(True)
    else:
        with locked('labels17'):audit()
