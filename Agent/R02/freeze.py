"""Single gate for holdout access. Abort before fitting unless upper bounds pass."""
from pathlib import Path
import json,os,hashlib,time
import numpy as np
R=Path(__file__).resolve().parent
def read(p):return json.loads((R/p).read_text())
def sha(p):return hashlib.sha256((R/p).read_bytes()).hexdigest()
def arrays(split,x):
    keys=['feat'+str(x),'target','A','P00','P10','P01','P11']
    dd={k:[] for k in keys}
    for p in sorted((R/'raw'/split).glob('*.npz')):
        with np.load(p) as a:
            for k in keys:dd[k].append(a[k].astype(np.float64))
    return {k:np.concatenate(v) for k,v in dd.items()}
def fit(x,decision):
    # All 40 tasks have exactly the same number of train and dev trajectories.
    assert decision['selected_x']==x and decision['gates']['X'+str(x)]['eligible']
    assert time.time()<1797376500
    X='feat'+str(x);y0='P%d0'%x;y1='P%d1'%x
    tr=arrays('train',x);dv=arrays('dev',x)
    loss=lambda a,k:((a[k]-a['target'])**2).mean(axis=(1,2))
    y=loss(tr,y0)-loss(tr,y1)
    mean=tr[X].mean(0);sd=tr[X].std(0).clip(min=1e-9);z=(tr[X]-mean)/sd
    w=np.linalg.solve(z.T@z+len(tr[X])*np.eye(z.shape[1]),z.T@(y-y.mean()))
    with (R/'raw/ridge.npz').open('xb') as f:np.savez(f,x=x,mean=mean,sd=sd,w=w,b=y.mean())
    score=((dv[X]-mean)/sd)@w+y.mean()
    pick=score>0
    control=np.random.default_rng(161202).permutation(pick)
    assert pick.sum()==control.sum()
    def calc(v):return np.where(v,loss(dv,y1),loss(dv,y0)).mean().item()
    dev_best=decision['dev_best']
    baseline={k:float(loss(dv,k).mean()) for k in ['A',dev_best['four'],dev_best['X'+str(x)]]}
    baseline['shuffle']=calc(control)
    chosen=calc(pick)
    return dict(dev_mse=chosen,y1_fraction=float(pick.mean()),baseline=baseline,
          retain=bool(.05<=pick.mean()<=.95 and chosen<min(baseline.values())),sha256=sha('raw/ridge.npz'))
if __name__=='__main__':
    assert not (R/'freeze.json').exists() and not (R/'raw/test').exists()
    dev=read('raw/stats/dev.json')
    d=dev['decision']
    assert sha('split.json')==dev['split_sha256']==read('sample_lock.json')['split_sha256']
    assert sha('work/r02.py')==dev['source_sha256']
    x=d['selected_x']
    report=dict(split_sha256=sha('split.json'),dev_sha256=sha('raw/stats/dev.json'),student_identity=dev['student_identity'],
              engine_sha256=sha('work/r02.py'),decision=d,files={k:sha(k) for k in ['PLAN.md','freeze.py','stats.py','sample_lock.json']})
    report['model']=None if x is None else fit(x,d)
    report['status']='no training' if x is None else ('retained for test' if report['model']['retain'] else 'withdrawn')
    report['time']=time.time()
    with (R/'freeze.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
    if report['status']=='retained for test':
        print('Online prefix verification required before holdout')
    else:
        with (R/'raw/holdout.allowed').open('x') as f:f.write(sha('freeze.json')+'\n')
