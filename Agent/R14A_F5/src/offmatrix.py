"""Validated offline shards and a calibration-only, deterministic selection."""
from offbase import *
def inputmeta():
    plan=sealed('plans/offline.json');batch=sealed('plans/offinputs.json')
    assert digest('plans/offline.json')==batch['selection']
    assert plan['N2']==routes(2) and plan['N5']==routes(5)
    assert plan['f5']==F5SHA and len(batch['batches'])==240
    return plan,batch
def labels(plan,group):
    if group=='core':return plan['N2']+plan['N5']
    assert group=='extra'
    return sum((plan['optional'][x] for x in ['overlap1','overlap2','unequal']),[])
def filename(group,j):
    return OUT/f'results/off/{group}/{j:03d}.npz'
def completed(group,count):
    return all(filename(group,j).is_file() for j in range(count))
def contents_signature(d):
    return sig({k:[x.dtype.str,x.shape,sha(x.tobytes())] for k,x in sorted(d.items()) if k!='signature'})
def writer(group,j,**d):
    fields={k:np.asarray(x) for k,x in d.items()}
    return pack(filename(group,j),**fields,signature=contents_signature(fields))
def load(group,j,plan,batch,manifest):
    d=arrays(filename(group,j))
    assert str(d['signature'])==contents_signature(d)
    assert str(d['run'])==manifest and int(d['batch'])==j
    assert d['route'].tolist()==labels(plan,group)
    assert d['input_sha256'].tolist()==batch['batches'][j]['inputs'] and str(d['noise'])==batch['noise']
    assert d['key'].tolist()==[w['key_sha256'].encode() for w in plan['windows'][4*j:4*j+4]]
    assert d['u'].shape==d['physical'].shape==(4,len(d['route']),8,7)
    assert d['u'].dtype==d['physical'].dtype==np.float32 and np.isfinite(d['u']).all()
    assert np.array_equal(np.sign(1.-2.*d['physical'][...,6]),d['cmd'])
    if group=='core':
        assert d['features'].shape==(4,7176) and np.isfinite(d['features']).all()
    return d
def aggregate(loss,ws):
    # batches vary suite fastest. Input cal/hold is complete and strictly balanced.
    order=sorted(range(len(ws)),key=lambda i:(SUITES.index(ws[i]['suite']),ws[i]['task_id'],ws[i]['rank'],ws[i]['band']))
    assert len(ws)==480 and len({(w['episode_key'],w['band']) for w in ws})==480
    return loss[order].reshape(40,4,3,-1).mean(2).mean(1).mean(0)
def loss6(u,base):
    return np.square(u[...,:6].astype(np.float64)-base[...,:6].astype(np.float64)).mean((-1,-2))
def lock_candidates():
    if not completed('core',120):return
    with mutex('cache/offlock.lock',wait=True):
        plan,batch=inputmeta()
        manifest=digest('plans/off_core.json')
        assert sealed('plans/off_core.json')['inputs']==digest('plans/offinputs.json')
        ws=plan['windows'][:480]
        assert all(w['subset']=='cal' and w['rank']<4 for w in ws)
        d=[load('core',j,plan,batch,manifest) for j in range(120)]
        paths=labels(plan,'core')
        u=np.concatenate([a['u'] for a in d])
        for n in (2,5):
            ref=paths.index('F36' if n==2 else 'F150')
            result=dict(N=n,selection=plan['selection'],windows=len(ws),selection_sha=batch['selection'],
                calibration_sha=sig([str(a['signature']) for a in d]),run=manifest,weight_sha256=F5SHA,noise_sha256=batch['noise'],winner={},rankings={})
            for fam in families(n):
                loss=loss6(u[:,[paths.index(f'{fam}_{mask}') for mask in MASKS]],u[:,ref:ref+1])
                scores=aggregate(loss,ws)
                ranked=sorted(zip(scores,MASKS))
                result['winner'][fam]=ranked[0][1]
                result['rankings'][fam]=[dict(U=m,mean_L=float(s)) for s,m in ranked]
            h=seal(f'plans/locked_N{n}.json',result)
            print('Locked',n,result['winner'],h,flush=True)
            event('locked',n=n,winner=result['winner'],sha256=h)
if __name__=='__main__':lock_candidates()
