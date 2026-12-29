"""Stand-alone read-only checks from exported tables, independent of the raw-ledger aggregator."""
import csv,math,itertools,json,hashlib
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict
root=Path(__file__).resolve().parents[1];out=root/'results'
def verify():
    if not __debug__:raise RuntimeError('assertions disabled')
    e=json.loads((root/'checks/pairs.json').read_bytes())
    assert e['status']=='PASS'
    for name,h in e['sha256'].items():
        with (out/name).open('rb') as f:
            digest=hashlib.sha256()
            for x in iter(lambda:f.read(1048576),b''):digest.update(x)
            assert digest.hexdigest()==h
    stats=json.loads((out/'pairs.json').read_bytes())
    with (out/'episodes.csv').open() as f:episodes=list(csv.DictReader(f))
    assert len(episodes)==len({x['pairing_key'] for x in episodes})==1200
    index={r['id']:r for r in episodes}
    names=['BS2-42','P42','F60','U36']
    tasks=sorted({r['task'] for r in episodes});rng=np.random.default_rng(42)
    assert len(index)==1200 and len(tasks)==24
    draws=defaultdict(list);raw=defaultdict(list)
    for task in tasks:
        rows=sorted((r for r in episodes if r['task']==task),key=lambda x:int(x['trial_index']))
        assert [int(r['trial_index']) for r in rows]==list(range(50))
        delta=np.array([[int(r['R20'])-int(r[k]) for k in names] for r in rows],dtype=np.int8)
        ind=rng.integers(0,50,size=(20000,50),dtype=np.int32)
        net=delta[ind].sum(axis=1,dtype=np.int32)
        for scope in ('All',rows[0]['group']):
            draws[scope].append(net);raw[scope].append(delta)
    for k in ('All','Close','Novel'):
        z=np.concatenate(raw[k]);ci=np.quantile(np.sum(draws[k],axis=0)*100/len(z),[.025,.975],axis=0)
        for j,n in enumerate(names):
            p=stats['pairs'][k][n]
            w,l=[int(np.count_nonzero(z[:,j]==x)) for x in (1,-1)]
            prob=min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/(2**(w+l)))
            assert (w,l,w-l)==(p['W'],p['L'],p['net']) and np.allclose(p['ci95_pp'],ci[:,j],rtol=0,atol=1e-12)
            assert abs(prob-p['p_exact'])<1e-12
    series=Counter();typ=defaultdict(Counter);seen=set()
    with (out/'requests.csv').open() as f:
        for key,g in itertools.groupby(csv.DictReader(f),lambda r:r['id']):
            assert key not in seen
            seen.add(key);ep=index[key];path=[]
            for i,r in enumerate(g):
                assert int(r['plan'])==i and int(r['control_start'])==12*i and int(r['executed'])==12
                assert r['pairing_key']==ep['pairing_key'] and int(r['depth_0'])+int(r['depth_1'])==42
                a=json.loads(r['scores']);u=1+a.index(max(a));gate=float(r['gate'])
                assert len(a)==20 and all(map(math.isfinite,(*a,gate)))
                v=u if gate>0 else 0
                assert int(r['proposal'])==u and int(r['route'])==v
                path.append(v);series['n']+=1;series['splits']+=int(v!=0)
            assert len(path)==60 and sum(v!=0 for v in path)==int(ep['splits'])
            series['switches']+=sum(v!=w for v,w in zip(path,path[1:]))
            bucket='all_p42' if max(path)==0 else 'all_split' if min(path)>0 else 'mixed'
            typ[bucket]['n']+=1
            for k in names[:2]:
                diff=int(ep['R20'])-int(ep[k]); typ[bucket][k]+=diff
                typ[bucket][k+'_w']+=int(diff>0);typ[bucket][k+'_l']+=int(diff<0)
    assert len(seen)==1200 and series['n']==72000 and series['switches']==stats['routing']['switches'] and series['splits']==stats['routing']['splits']
    assert typ['all_p42']['P42_l']==typ['all_p42']['P42_w']==0
    return dict(status='PASS',aggregate=dict(series),cases={k:dict(v) for k,v in typ.items()})
if __name__=='__main__':print(json.dumps(verify(),sort_keys=True))
