from common13 import *
import numpy as np

def savearray(p,x):
    tmp=p.with_suffix('.partial')
    with tmp.open('wb') as f:np.save(f,x,allow_pickle=False);f.flush();os.fsync(f.fileno())
    if p.exists():
        require(sha(tmp)==sha(p),'array mismatch');tmp.unlink()
    else:os.replace(tmp,p)
    return sha(p)

def build():
    index=read(P/'index.json')
    lengths=np.asarray(index['lengths'],np.int64)
    labs=np.asarray(index['strata'])
    assert len(labs)==len(lengths)==(27500 if TWIN else 24000) and (lengths>0).all()
    ends=lengths.cumsum()
    N=END*GB
    starts=ends-lengths
    strata,code=np.unique(labs,return_inverse=True)
    assert len(strata)==(100 if TWIN else 24)
    sizes=np.bincount(code,weights=lengths).astype('i8')
    quota=(sizes*N)//ends[-1]
    rem=N-quota.sum()
    quota[np.argsort(-(sizes*N%ends[-1]),kind='stable')[:rem]]+=1
    assert quota.min()>0
    rng=np.random.default_rng(42)
    order=rng.permutation(np.repeat(np.arange(len(sizes)),quota))
    out=np.zeros((N,2),dtype=np.int32)
    summary={};rms=[]
    strata_samples=[]
    for i,label in enumerate(strata):
        eps=np.where(code==i)[0];n=int(sizes[i]);q=int(quota[i])
        idx=np.flatnonzero(order==i)
        picks=np.concatenate([rng.permutation(n) for _ in range((q+n-1)//n)])[:q]
        end=lengths[eps].cumsum()
        pos=end.searchsorted(picks,side='right')
        off=picks-(end-lengths[eps])[pos]
        ep=eps[pos]
        out[idx,0]=ep;out[idx,1]=off
        valid=np.flatnonzero(off+E<lengths[ep])
        assert len(valid)
        spread=rng.permutation(valid)
        first=np.unique(ep[spread],return_index=True)[1]
        first=rng.permutation(spread[first])
        choose=np.concatenate([first,np.setdiff1d(spread,first)])[:128]
        rms.extend(idx[choose].tolist())
        strata_samples.append([int(idx[0]),int(idx[-1])])
        summary[str(label)]=dict(total=n,episodes=len(eps),draws=q,unique=min(q,n),covered_eps=len(np.unique(ep)),valid_future=len(valid),rms=len(choose),rms_eps=len(np.unique(ep[choose])))
    epi=out[:,0];off=out[:,1];duration=lengths[epi]-off
    arr=np.zeros(N,dtype=[('episode','i4'),('t','i4'),('valid','u1'),('future','?'),('sc','?'),('choice','u1'),('u','f4'),('main_seed','i8'),('aux_seed','i8')])
    arr['episode']=epi;arr['t']=off;arr['valid']=np.minimum(duration,32);arr['future']=duration>E
    arr['sc'][::4]=True
    arr['choice']=rng.integers(0,4,N,dtype='u1')
    arr['u']=rng.random(N,dtype='f4')
    for key in ('main_seed','aux_seed'):arr[key]=rng.integers(0,2**63-1,N,dtype='i8')
    arr=arr.reshape(END,GB)
    assert (arr['future'].sum(1)>0).all() and (arr['sc'].sum(1)==32).all()
    ids=rng.choice(END,16,replace=False)
    unique=int(np.minimum(quota,sizes).sum())
    files={'windows.npy':arr,'rms.npy':np.array(rms,dtype='i8'),'anchors.npy':(starts[epi]+off).astype('i4')}
    hashes={k:savearray(P/k,v) for k,v in files.items()}
    config=dict(bench=BENCH,seed=42,H=32,E=E,D=DIM,V=V,Kv=4,Ka=4,eval_N=2,noise=42,steps=END,batch=GB,positions=N,windows=int(ends[-1]),valid_windows=int(np.maximum(lengths-E,0).sum()),future=int(arr['future'].sum()),epochs=N/int(ends[-1]),covered_episodes=len(np.unique(epi)),unique=unique,repeat_fraction=1-unique/N,rms=len(rms),rms_method='up to 128 valid scheduled pairs per stratum spread over episodes, RMS over views and space per channel',calibration_zero_based=ids.tolist(),probe_zero_based=int(ids[0]),augmentation='none',norm='E original',strata=summary,sha256=hashes,index=sha(P/'index.json'),revision=index['revision'],step_denominator=[8,5,4,2],planner=sha(__file__))
    write(P/'schedule.json',config,True)
    print(stamp(),{k:v for k,v in config.items() if k!='strata'})
if __name__=='__main__':
    with locked(R/'plan.lock'):
        if (P/'schedule.json').exists():
            stored=read(P/'schedule.json')
            assert sha(P/'index.json')==stored['index'] and all(sha(P/k)==h for k,h in stored['sha256'].items())
        else:build()
