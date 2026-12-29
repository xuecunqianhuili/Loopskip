"""Numerically independent end-to-end acceptance. Does not import fit, collection or evaluation code."""
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
import csv,json,math,sys,time,os,itertools
import numpy as np
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[1]
assert ROOT.name=='R21' and ROOT==Path.cwd() and __debug__
def read(path):return json.loads(Path(path).read_bytes())
def sha(path):return sha256(Path(path).read_bytes()).hexdigest()
def canon(obj):return sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def array(path):
    with np.load(path,allow_pickle=False) as d:return {k:d[k] for k in d.files}
def csvrows(name):
    with open('results/'+name+'.csv',newline='') as f:yield from csv.DictReader(f)
def validate_offline(lock):
    dat=array('results/labels.npz');pred=array('results/fit_predictions.npz')
    assert len(set(dat['branch_key']))==7680 and len(set(dat['root_key']))==2560
    assert np.array_equal(pred['branch_key'],dat['branch_key'])
    t=dat['split']=='train';dev=dat['split']=='dev'
    assert t.sum()==5760 and dev.sum()==1920 and not set(dat['root_key'][t])&set(dat['root_key'][dev])
    raw={};seen=set()
    for row in csvrows('branch_index'):
        assert row['kind'] in ('fast','slow')
        k=row['root_key'],int(row['step']),row['kind']
        assert k not in seen;seen.add(k)
        raw[row['source']]=row['raw_sha256']
    assert len(raw)==3840 and len(seen)==15360
    for path,v in raw.items():assert sha(path)==v
    a=dat['R_A'].astype(int);b=dat['R_B'].astype(int)
    f=dat['R_F'].astype(int);s=dat['R_S'].astype(int)
    assert np.array_equal(dat['R_42'],np.where(dat['g']>0,b,a))
    assert np.count_nonzero(a[t]-b[t])==58
    x=dat['h'].astype(float);z=x[t];mu=z.mean(0);scale=np.maximum(z.std(0),1e-6)
    y=np.stack([f-a,s-a],axis=1)[t];x0=(z-mu)/scale
    # Equal 3 x 48 x 40 design, centered targets and intercept-free ridge for slopes.
    assert (dat['q'][t]==1/5760).all()
    beta=np.linalg.solve(x0.T@x0+len(z)*np.eye(64),x0.T@(y-y.mean(0)))
    coeff=np.row_stack((beta/scale[:,None],y.mean(0)-mu@(beta/scale[:,None])))
    info=read('weights/router.json')
    np.testing.assert_allclose(info['raw32'],coeff,rtol=1e-5,atol=1e-9)
    xpred=x@coeff[:-1]+coeff[-1]
    estimates=np.column_stack((pred['q39'],pred['q45']))
    np.testing.assert_allclose(xpred,estimates,atol=1e-6,rtol=1e-6)
    assert np.array_equal(pred['q42'],np.maximum(dat['g'],0))
    eta=np.float32(lock['eta'])
    idx=np.argmax(np.stack([pred['q42'],pred['q39']+eta,pred['q45']-eta]),axis=0)
    chosen=np.take(np.array([42,39,45]),idx)
    assert np.array_equal(pred['choice'],chosen)
    weights=dat['plans'][dev].astype(int)
    counts=[int(weights[chosen[dev]==b].sum()) for b in (39,42,45)]
    assert counts==lock['dev_counts']
    assert math.isclose((chosen[dev]@weights)/weights.sum(),lock['dev_mean'])
    decks=np.array(counts,dtype=np.int64)*10000;size=sum(counts);seats=decks//size
    for i in np.argsort(-(decks%size),kind='stable')[:10000-seats.sum()]:seats[i]+=1
    assert seats.tolist()==lock['counts']
    return dict(anchors=len(a),new_branches=len(seen),dev_weighted=counts,train_size=len(y),
        float32_error=float(np.max(abs(estimates-xpred))),calibrated_mean=lock['dev_mean'])
def key(row):return row['suite'],int(row['task_id']),int(row['episode'])
def identity(r):return (r['wave'],r['slot'],r['initial_state_sha256'],r['first_frame_sha256'],r['noise_sha256'],r['input_sha256'][0],r['proprio_sha256'][0])
def deck(k,counts):
    seed=int(sha256(json.dumps([21042,'/'.join(map(str,k))],separators=(',',':')).encode()).hexdigest(),16)
    return np.random.default_rng(seed).permutation(np.repeat(np.array([39,42,45]),counts))
def validate_runs(lock,summary):
    out={};proof={};data={};triples=list(itertools.combinations(range(1,7),3));eta=np.float32(lock['eta'])
    runs={'Adaptive':'recordings/Adaptive','Shuffle':'recordings/Shuffle','R17':'../R17/recordings',
        'P42':'../R14B/recordings/P42','BS2-42':'../R14C/recordings/BS2-42','F60':'../R14B/recordings/F60'}
    for case,folder in runs.items():
        new=case in ('Adaptive','Shuffle');batches=physical=0;tiers=Counter();episodes={};requests=0
        for w in range(500):
            path=Path(folder)/f'wave_{w:03d}.json'
            if not path.exists() and not new:continue
            wave=read(path);rows=wave['rows']
            assert len(rows)==4 and wave['sha256']==canon(rows)
            for i,r in enumerate(rows):
                k=key(r);assert k not in episodes and r['slot']==i and r['wave']==w
                assert r['success']==(r['terminal']=='success')
                assert r['success'] or r['steps']==(700 if k[0]=='libero_10' else 400)
                assert r['requests']==math.ceil(r['steps']/8)
                episodes[k]=(identity(r),int(r['success']));requests+=r['requests']
                if not new:continue
                assert r['deployment']==lock['signature']
                seq=deck(k,lock['counts']) if case=='Shuffle' else None
                calls=[]
                for j,t in enumerate(r['call_trace']):
                    assert t['q42']==max(0,t['gate'])
                    pred=[42,39,45][int(np.argmax([t['q42'],float(np.float32(t['q39'])+eta),float(np.float32(t['q45'])-eta)]))]
                    tier=int(seq[j]) if seq is not None else pred
                    assert t['adaptive']==pred and t['budget']==tier
                    u=set(triples[t['proposal']-1]);assert sorted(u)==t['U']
                    a=u if tier==45 or tier==42 and t['gate']>0 else set()
                    b=set(range(1,7))-(u if tier==39 or tier==42 and t['gate']>0 else set())
                    actual=[sorted(set(range(3))|{2+k for k in p}|set(range(h,30))) for p,h in ((a,21),(b,9))]
                    assert actual==t['steps_slots'] and sum(map(len,actual))==tier
                    calls.append(tier);tiers[tier]+=1
                assert len(calls)==r['requests']
                data[case,k]=(int(r['success']),calls,r['steps'],r['episode_s'],r['planning_s'])
            if new:
                for j in range(max(r['requests'] for r in rows)):
                    live=[r for r in rows if j<r['requests']]
                    trace=[r['call_trace'][j] for r in live]
                    union=[sorted(set().union(*(t['steps_slots'][k] for t in trace))) for k in [0,1]]
                    n=sum(map(len,union));assert 39<=n<=48
                    assert all(t['physical_calls']==n and t['batch_slots']==union for t in trace)
                    physical+=n;batches+=1
        out[case]=episodes
        score=sum(v[1] for v in episodes.values())
        long=sum(v[1] for k,v in episodes.items() if k[0]=='libero_10')
        z=summary[case] if new else summary['history'][case]
        assert (z['success'],z['long'],z['requests'])==(score,long,requests)
        proof[case]=dict(episodes=len(episodes),success=score,long=long,requests=requests)
        if new:
            assert len(episodes)==2000 and sum(tiers.values())==requests
            assert batches==z['batches'] and physical==z['physical_calls']
            assert all(z['n'+str(k)]==tiers[k] for k in (39,42,45))
            avg=sum(k*w for k,w in tiers.items())/requests
            assert abs(avg-z['mean_cost'])<1e-12
            proof[case].update(tiers={str(k):v for k,v in tiers.items()},mean=avg,batches=batches,physical=physical)
    ecount=0
    for v in csvrows('episodes'):
        ok,calls,steps,elapsed,planning=data[v['case'],key(v)]
        assert int(v['steps'])==steps and int(v['logical_calls'])==sum(calls) and (v['success']=='True')==bool(ok)
        assert elapsed==float(v['episode_s']) and planning==float(v['planning_s'])
        assert list(map(int,v['tier_sequence'].split()))==calls
        ecount+=1
    assert ecount==4000
    tasks=list(csvrows('tasks'));assert len(tasks)==40
    for row in tasks:
        for case in ('Adaptive','Shuffle'):
            group=[data[case,(row['suite'],int(row['task_id']),i)] for i in range(50)]
            assert int(row[case+'_success'])==sum(r[0] for r in group)
            assert math.isclose(float(row[case+'_p95_episode_s']),np.quantile([r[3] for r in group],.95))
            assert int(row[case+'_switches'])==sum(int(np.count_nonzero(np.diff(r[1]))) for r in group)
    return out,proof
def compare(out,summary):
    a=out['Adaptive'];pairs={(z['baseline'],z['scope']):z for z in summary['pairs']}
    checks=[];gaps=0
    for k,b in out.items():
        if k=='Adaptive':continue
        matched={key:a[key][1]-b[key][1] for key in a.keys()&b.keys() if a[key][0]==b[key][0]}
        gaps+=len(a)-len(matched)
        for scope,n in (('all',2000),('Long',500)):
            items=defaultdict(list)
            for ep,val in matched.items():
                if scope=='all' or ep[0]=='libero_10':items[ep[:2]].append(val)
            if sum(map(len,items.values()))<n:
                assert (k,scope) not in pairs;continue
            w=l=0;rng=np.random.default_rng(42);boot=np.zeros(20000)
            for task in sorted(items):
                v=items[task];assert len(v)==50
                p=v.count(1);q=v.count(-1);w+=p;l+=q
                draw=rng.multinomial(50,[p/50,q/50,1.-(p+q)/50],size=20000)
                boot+=draw[:,0]-draw[:,1]
            ci=np.quantile(boot,[.025,.975])*(100/n)
            prob=binomtest(w,w+l,.5).pvalue if w+l else 1.
            row=pairs[k,scope]
            assert [w,l,w-l]==[row[x] for x in ('W','L','net')]
            np.testing.assert_allclose([*ci,prob,(w-l)*100/n],[row[x] for x in ('low95_pp','high95_pp','p_exact','pp')],atol=1e-12)
            checks.append([k,scope,w,l,prob])
    assert gaps==len(summary['pair_gaps'])
    return dict(pairs=checks,gaps=gaps)
def main(readonly):
    lock=read('plans/deployment.json');summary=read('results/summary.json')
    assert read('plans/run.json')['spec']['deployment']==lock['signature']
    assert sha('weights/router.pt')==lock['router_sha256']
    assert read('checks/control_audit.json')['mismatches']==0
    assert read('checks/reload.json')['decision_mismatches']==0
    assert len(read('checks/collection_anchor.json')['data']['staticB1'])==61
    offline=validate_offline(lock)
    out,proof=validate_runs(lock,summary)
    matched=compare(out,summary)
    report=Path('RETURN.md').read_text();receipt=read('checks/report.json')
    assert receipt['status']=='PASS' and receipt['readback']
    assert all(sha(k)==v for k,v in receipt['files'].items())
    lat=read('results/latency.json')
    assert lat['status']=='PASS' and 'B1_PENDING' not in report
    for k,z in proof.items():
        assert f"{z['success']}/{z['episodes']}" in report and f"{lat['cases'][k]['mean_ms']:.2f}" in report
    result=dict(status='PASS',offline=offline,closed=proof,comparisons=matched,router=sha('weights/router.pt'),
                latency=sha('results/latency.json'),report=sha('RETURN.md'),source=sha(__file__))
    path=Path('checks/independent.json')
    if not readonly and not path.exists():
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(path)
    assert read(path)==result
    print('Independent verification PASS',result)
if __name__=='__main__':main('--readonly' in sys.argv)
