"""Independent recomputation from flat ledgers. No fitting, model calls or simulation."""
import csv,json,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
from bench_records import read,lines,native
R=Path(__file__).resolve().parent
D=R/'raw'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def csvrows(p):
    with p.open() as stream:return list(csv.DictReader(stream))
def validate_windows():
    freeze=read(R/'freeze.json')
    assert sha(R/'split.json')==freeze['split_sha256'] and sha(D/'stats/dev.json')==freeze['dev_sha256']
    assert all(sha(R/k)==v for k,v in freeze['files'].items())
    assert freeze['status']=='no training' and freeze['model'] is None
    split=read(R/'split.json')
    ledger=csvrows(R/'paired_windows.csv')
    groups=['train','dev']+(['test'] if (D/'stats/test.json').exists() else [])
    if 'test' in groups:
        assert freeze['time']<read(D/'state/06-test.json')['start']
    seen=set();reports={}
    for g in groups:
        data=[x for x in ledger if x['split']==g]
        assert [int(x['idx']) for x in data]==[x['idx'] for x in split[g]]
        assert len(data)==(1280 if g=='train' else 640)
        counts=Counter(int(x['task']) for x in data)
        assert len(counts)==40 and len(set(counts.values()))==1
        assert set(Counter(x['ep'] for x in data).values())=={4}
        assert not seen.intersection(x['ep'] for x in data);seen.update(x['ep'] for x in data)
        rows=read(D/'stats'/f'{g}.json')['all']
        paths=['A','G6','P00','P10','P01','P11']
        m={p:np.array([float(v[p+'_mse']) for v in data]) for p in paths}
        for j,f in enumerate(sorted((D/g).glob('*.npz'))):
            with np.load(f) as a:
                assert a['ix'].tolist()==[int(x['idx']) for x in data[4*j:4*j+4]]
                y=a['target'].astype('float64')
                for p in paths:
                    assert np.max(np.abs(np.square(a[p]-y).mean((1,2))-m[p][4*j:4*j+4]))<1e-14
                meta=json.loads(str(a['metadata']))
                assert meta['identity']['implementation']==freeze['engine_sha256']
                for p in paths:
                    assert [len(step) for step in meta['trace'][p]]==([30,30] if p=='G6' else [18,18])
                if not j:assert max(meta['parity'].values())<1e-5
        three=np.minimum(np.minimum(m['P00'],m['P10']),m['P01'])
        four=np.minimum(three,m['P11']); m.update(min_three=three,min_four=four)
        y0=m['P01']-m['P00']; y1=m['P11']-m['P10']
        contrasts={'min_three-A':three-m['A'],'min_four-A':four-m['A'],'Y_X0':y0,'Y_X1':y1,'interaction':y1-y0}
        means={k:float(v.mean()) for k,v in m.items()}
        for k,v in means.items():assert abs(v-rows['scores'][k]['mse'])<1e-12
        for k,v in contrasts.items():
            assert abs(float(v.mean())-rows['effects'][k]['delta'])<1e-12
        # Re-draw means of complete trajectories directly. No subjects are dropped.
        task=np.asarray([int(x['task']) for x in data]);ep=np.asarray([int(x['ep']) for x in data])
        rng=np.random.default_rng(161202)
        boot=np.zeros((10000,5));values=np.column_stack(list(contrasts.values()))
        for t in range(40):
            ids=np.unique(ep[task==t])
            demos=np.asarray([values[ep==i].mean(0) for i in ids])
            boot+=demos[rng.integers(len(ids),size=(10000,len(ids)))].mean(1)/40
        ci=np.quantile(boot,[.025,.975],axis=0)
        for j,k in enumerate(contrasts):
            assert np.allclose(ci[:,j],[rows['effects'][k]['lo'],rows['effects'][k]['hi']],rtol=0,atol=1e-12)
        reports[g]=dict(n=len(data),mse=means,ci={k:ci[:,j].tolist() for j,k in enumerate(contrasts)},sign_agreement=float(np.mean(np.sign(y0)==np.sign(y1))))
    return reports
def validate_closed():
    rows=csvrows(R/'runs.csv');all_seen={};commits={};effective={};summary=[]
    for x in csvrows(R/'harness_benchmark.csv'):
        root=D/'bench'/x['name']
        plan,db,items,native_rows,errors=native(root)
        assert plan['eval_id']==x['eval_id']
        episodes=lines(root/'episodes.jsonl')
        assert len(episodes)==int(x['valid'])==len(native_rows)
        assert abs(len(episodes)*3600/float(x['wall_s'])-float(x['episodes_h']))<1.e-8
        byid={r['eid']:r for r in native_rows.values()}
        for e in episodes:
            r=byid[e['eid']]
            assert e['success']==(r['status']=='success') and e['initial_state_sha256']==r['metrics']['initial_state_sha256']
            if x['group']=='calibration':continue
            key=(e['suite'],e['task'],e['init'],e['initial_state_sha256'])
            assert (e['policy'],key) not in all_seen
            all_seen[e['policy'],key]=int(e['success'])
            assert e['eid'] not in commits
            commits[e['eid']]=e
            a=effective.setdefault(key,{})
            a[e['policy']]=e['success']
        summary.append(dict(name=x['name'],valid=len(episodes),failure=sum(not e['success'] for e in episodes),errors=len(errors)))
    index=read(D/'pairs.json')
    assert index['valid']==len(commits) and not index['duplicates'] and not index['errors']
    assert {e['eid'] for e in rows if e['kind']=='development'}==set(commits)
    pairs=csvrows(R/'paired_failures.csv')
    for label,record in index['comparisons'].items():
        x,y=label.split('->')
        covered=Counter((s[x],s[y]) for s in effective.values() if x in s and y in s)
        for key,value in [((1,1),'both_success'),((1,0),'new_failure'),((0,1),'rescue'),((0,0),'both_fail')]:
            assert covered[key]==record['all'][value]==sum(e['comparison']==label and e['outcome']==value for e in pairs)
        for row in (r for r in pairs if r['comparison']==label):
            assert commits[row['left_eid']]['initial_state_sha256']==commits[row['right_eid']]['initial_state_sha256']==row['initial_state_sha256']
    return dict(checked=len(commits),runs=summary,triplets=sum({'A','G6','Joint'}<=set(s) for s in effective.values()))
if __name__=='__main__':
    r=dict(offline=validate_windows(),bench=validate_closed())
    (D/'verified.json').write_text(json.dumps(r,indent=2))
    print('recalculated',[(k,v['n']) for k,v in r['offline'].items()],'episodes',r['bench']['checked'],'triples',r['bench']['triplets'])
