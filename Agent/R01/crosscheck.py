"""Read-only independent audit from saved arrays. No model, fitting or rollout."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parent
def read(name): return json.loads((R/name).read_text())
def rows(name):
    with (R/name).open() as f: return list(csv.DictReader(f))
def check(x,y,tol=1.e-12):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),atol=tol,rtol=0)
def audit_interval(d,ep,out):
    ids,labels=np.unique(ep,return_inverse=True)
    m=len(ids)
    totals=np.bincount(labels,weights=d)
    counts=np.bincount(labels)
    sims=np.random.default_rng(151201).choice(m,size=(10000,m))
    lo,hi=np.percentile(totals[sims].mean(1)/counts[sims].mean(1),[2.5,97.5])
    check([d.mean(),lo,hi,m,sum(d<0),sum(d>0),sum(d==0)],
          [out[k] for k in ('delta','lo','hi','groups','wins','losses','ties')])
def trace(plan):
    result=[]
    for part in plan.split('|'):
        rounds=part.split('/')
        schedule=[[j,j] for j in range(3)]
        for n,mask in enumerate(rounds):
            assert list(mask)==sorted(set(mask)) and set(mask)<=set('012345')
            schedule += [[27-6*(len(rounds)-n)+int(x),3+int(x)] for x in mask]
        schedule += [[27,9],[28,10],[29,11]]
        result.append(schedule)
    return result
def metrics(a,t,g):
    mse=np.square(a-t).mean(axis=1)
    return dict(mse=mse.mean(axis=1),xyz=mse[:,:3].mean(1),rotation=mse[:,3:6].mean(1),
        gripper=mse[:,6],direction=np.mean((a[:,:,6]>0)!=(t[:,:,6]>0),axis=1),
        magnitude=np.mean((np.abs(a[:,:,6])-np.abs(t[:,:,6]))**2,axis=1),
        toG6=np.mean((a-g)**2,axis=(1,2)))

def audit(split):
    config=read('freeze.json')
    summary=read('summary.json')[split]
    def table(name):
        return [r for r in rows(name+'.csv') if r['split']==split]
    data,route,agg=map(table,['paired_windows','routing','runs'])
    assert (len(data),len(route),len(agg))==(80,80,430)
    npzs=[]; actual=[]; records=[]
    for j in range(0,80,4):
        with np.load(R/f'raw/{split}/{j:03d}.npz') as z:
            raw=dict(z)
        meta=json.loads(str(raw.pop('meta')))
        assert meta['identity']['step']==21700
        assert meta['plans']['C']==['45/234/0134/035|35/2345/135/345',4]
        assert meta['plans']['A']==['012345/012345|012345/012345',4]
        for k,(code,gear) in meta['plans'].items():
            assert gear==(4 if k in ('A','C') else 6)
            assert meta['trace'][k]==trace(code)
            assert [len(s) for s in trace(code)]==([30,30] if k=='G6' else [18,18])
        assert meta['trace']['A']==meta['trace']['B'] and meta['trace']['C']==meta['trace']['D']
        with np.load(R/f'raw/actual_{split}/{j:03d}.npz') as z:
            assert np.array_equal(raw['ix'],z['ix'])
            rep=json.loads(str(z['report']))
            for group in rep['paths']:
                assert meta['trace'][group['path']]==group['actual']
                assert all(rep['labels'][i]==group['path'] for i in group['ids'])
            assert sorted(i for group in rep['paths'] for i in group['ids'])==list(range(4))
            records+=rep['labels']
            actual.append(z['router'])
        npzs.append(raw)
    arr={k:np.concatenate([z[k] for z in npzs]) for k in npzs[0]}
    target=arr.pop('target').astype(float)
    ix=arr.pop('ix')
    x=arr.pop('state')
    assert x.shape==(80,8)
    assert len(np.unique(ix))==80
    sw=np.any(np.diff(target[:,:,6]>0,axis=1),axis=1)
    roster=read('split.json')[split]
    for d,r,orig,idx,s in zip(data,route,roster,ix,sw):
        assert idx==orig['idx'] and s==orig['switch']
        assert all(d[key]==r[key]==str(v) for key,v in orig.items())
    ep=np.array([int(r['ep']) for r in data])
    tasks=np.array([int(r['task']) for r in data])
    assert len(set(ep))==len(set(tasks))==40 and set(Counter(ep).values())=={2}
    theta=np.asarray(config['theta'],dtype=np.float32)
    pred=np.sum(x*theta[:8],axis=1)+theta[8]
    check(pred,[r['frozen_score'] for r in route],5.e-9)
    assert list(np.where(pred>0,'C','A'))==records==[r['actual_frozen'] for r in route]
    if split=='test': check(pred,[r['score'] for r in route],5.e-9)
    flags=np.array([float(r['score'])>0 for r in route])
    assert list(np.where(flags,'C','A'))==[r['selected'] for r in route]
    rng=np.random.default_rng(15942)
    permutations=np.array([flags[rng.permutation(80)] for _ in range(10000)])
    assert (permutations.sum(1)==flags.sum()).all()
    assert list(np.where(permutations[0],'C','A'))==[r['shuffled'] for r in route]
    arr['router']=np.where(flags[:,None,None],arr['C'],arr['A'])
    arr['shuffled']=np.where(permutations[0,:,None,None],arr['C'],arr['A'])
    arr['replayed']=np.concatenate(actual)
    ref=np.where((pred>0)[:,None,None],arr['C'],arr['A'])
    check(np.max(np.abs(ref-arr['replayed'])),summary['timing']['max_routed_error'])
    assert np.max(np.abs(ref-arr['replayed']))<1e-4
    S={k:metrics(v.astype(float),target,arr['G6'].astype(float)) for k,v in arr.items()}
    M={k:s['mse'] for k,s in S.items()}
    for k,s in S.items():
        for metric,values in s.items():
            check(values,[d[k+'_'+metric] for d in data])
    groups={'all':np.ones(80,bool),'stable':~sw,'switch':sw}
    groups.update({f'task{i}':tasks==i for i in range(40)})
    assert len(set((r['path'],r['subset']) for r in agg))==430
    for a in agg:
        mask=groups[a['subset']]
        assert int(a['n'])==mask.sum()
        for metric,values in S[a['path']].items():
            check(values[mask].mean(),a[metric])
    print(split,{k:round(v.mean(),10) for k,v in M.items()})
    for key,vals in summary['effects'].items():
        def diff(field):
            d={p:s[field] for p,s in S.items()}
            return ((d['D']-d['B'])-(d['C']-d['A'])) if key=='interaction' else d[key[0]]-d[key[1]]
        d=diff('mse')
        audit_interval(d,ep,vals)
        check([diff('gripper').mean()/7, (diff('xyz')+diff('rotation')).mean()/2,
               d[sw].mean(),d[~sw].mean(),d[np.argsort(abs(d))[:-3]].mean(),np.median(d)],
              [vals[k] for k in ('grip_part','pose','switch','stable','trimmed','median')])
        if key=='CA':
            i=abs(d).argmax()
            print('CA max',ix[i],ep[i],d[i], 'share',d[i]/d.sum(),
                  'omit one/episode',np.delete(d,i).mean(), d[ep!=ep[i]].mean(),
                  'range omit one demo', min(d[ep!=u].mean() for u in set(ep)),max(d[ep!=u].mean() for u in set(ep)))
        print(key,d.mean(),sum(d<0),sum(d>0),sum(d==0))
    for label,mask in [('stable',~sw),('switch',sw)]:
        for k,record in summary['conditions'][label].items():
            audit_interval((M[k[:-1]]-M[k[-1]])[mask],ep[mask],record)
    for name,paths in [('K2/4 G4',['A','C']),('K2/4 G6',['B','D']),('native-v08',['A','D']),('K4 G6',['D','v05','v10'])]:
        info=summary['room'][name]
        best=min(paths,key=lambda k:M[k].mean())
        opt=np.min([M[p] for p in paths],axis=0)
        labels=[min(paths,key=lambda p:M[p][i]) for i in range(80)]
        assert labels==[r[name+'_oracle'] for r in route] and Counter(labels)==info['freq']
        assert best==info['best'] and info['frozen']==config['best'][name]
        if split=='dev': assert best==info['frozen']
        gains=M[best]-opt
        bydemo=sorted(gains[ep==u].sum() for u in set(ep))
        check([M[best].mean(),M[info['frozen']].mean(),opt.mean(),gains.mean(),sum(bydemo[-3:])/sum(bydemo),sum(g>0 for g in bydemo)],
              [info[k] for k in ['fixed','frozen_loss','oracle','gap','top3share','n_gain']])
    a,c,v=M['A'],M['C'],M['router']
    check(c-np.minimum(c,a),[r['oracle_gain'] for r in route])
    check(c-v,[r['frozen_gain'] for r in route])
    q=summary['routing']
    expected=np.average([a,c],axis=0,weights=[(~flags).sum(),flags.sum()])
    rand=np.where(permutations,c,a).mean(1)
    check(np.percentile(rand,[2.5,97.5]),q['shuffle_interval'])
    check([v.mean(),expected.mean(),rand[0],(1+sum(rand<=v.mean()))/10001,S['router']['direction'].mean(),sum(flags)],
          [q[k] for k in ['mse','shuffle_mean','shuffle','p','grip','C']])
    for k,base in [('A',a),('C',c),('shuffle',expected)]: audit_interval(v-base,ep,q['delta_'+k])
    print('frequency, exact null, MC mean, p, replay max deviation',sum(flags),expected.mean(),rand.mean(),q['p'],summary['timing']['max_routed_error'])
    return set(ep)

if __name__=='__main__':
    assert not audit('dev').intersection(audit('test'))
    print('OK: 160 windows, 860 aggregate rows, 160 routing records, 40 actual replay batches.')
