"""A single planning-time decision, fixed for both steps, with full-video KV."""
import json,time,hashlib,os,sys
from pathlib import Path
import numpy as np
from summarize import R,read,scores,sets,ci
def fit(x,d):
    scale=np.maximum(x.std(0),1e-5);avg=x.mean(0)
    z=(x-avg)/scale
    target=d.clip(-.04,.04)
    coef=np.linalg.solve(z.T@z+np.eye(z.shape[1])*len(x)*.5,z.T@(target-target.mean()))/scale
    return np.r_[coef,target.mean()-avg@coef].astype(np.float32)
def score(x,theta):
    return x.astype(np.float32)@theta[:8]+theta[8]
def freeze():
    rows,y,_=read('dev');loss={p:a['mse'] for p,a in scores(y).items()}
    x=y['state'];d=loss['A']-loss['C']
    coef=fit(x,d)
    cfg=dict(best={k:min(paths,key=lambda p:loss[p].mean()) for k,paths in sets.items()},
             sha={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('r01.py'),Path('route.py'),R/'hypothesis.md',R/'split.json',R/'raw/weights.sha256']},
             theta=coef.tolist(),time=time.strftime('%FT%TZ'),c_fraction=float((score(x,coef)>0).mean()))
    cfg['independent_rollout']=np.where(np.random.default_rng(15942).random(88)<cfg['c_fraction'],'C','A').tolist()
    with (R/'freeze.json').open('x') as h:json.dump(cfg,h,indent=1)
def evaluate(group):
    cfg=json.loads((R/'freeze.json').read_text());coef=np.array(cfg['theta'],np.float32)
    rows,y,_=read(group);x=y['state'];ep=np.array([r['ep'] for r in rows])
    s=scores(y);a=s['A']['mse'];c=s['C']['mse'];d=a-c
    pred=score(x,coef)
    full=pred.copy()
    if group=='dev':
        for j in np.unique(ep):
            fitidx=ep!=j
            pred[~fitidx]=score(x[~fitidx],fit(x[fitidx],d[fitidx]))
    choose=pred>0
    rng=np.random.default_rng(15942);shuffled=np.stack([rng.permutation(choose) for _ in range(10000)])
    choices={'router':choose,'shuffled':shuffled[0]}
    for name,flags in choices.items():
        y[name]=np.where(flags[:,None,None],y['C'],y['A'])
    stats=scores(y);v=stats['router']['mse']
    permloss=(a-shuffled*d).mean(1)
    expected=a-choose.mean()*d
    results=dict(split=group,C=int(choose.sum()),agreement=float((choose==(d>0)).mean()),
        mse=v.mean(),A=a.mean(),C_fixed=c.mean(),shuffle=stats['shuffled']['mse'].mean(),
        shuffle_mean=expected.mean(),shuffle_interval=np.quantile(permloss,[.025,.975]).tolist(),
        p=(1+int((permloss<=v.mean()).sum()))/10001,grip=stats['router']['direction'].mean(),
        A_grip=stats['A']['direction'].mean(),delta_A=ci(v-a,ep),delta_C=ci(v-c,ep),
        delta_shuffle=ci(v-expected,ep),realized_vs_A=(a.mean()-v.mean())/(a.mean()-np.minimum(a,c).mean()),
        passed=bool(v.mean()<min(a.mean(),c.mean(),expected.mean()) and stats['router']['direction'].mean()<=stats['A']['direction'].mean()))
    return results,dict(score=pred,frozen_score=full,selected=np.where(choose,'C','A'),shuffled=np.where(shuffled[0],'C','A')),y
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    print(json.dumps(evaluate('dev' if sys.argv[1]=='freeze' else sys.argv[1])[0],indent=1))
