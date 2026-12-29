"""R20 GR1 Router fitting. The only input datasets are R20 demonstrations and fresh simulation labels.

Use with R20/env.sh in order: propose, final (may overlap fill), gate, calibrate.
The selftest command confines synthetic labels and temporary models to R20/tmp/router_*.
"""
import argparse
import contextlib
import csv
import fcntl
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import router20 as M

ROOT = M.ROOT
SOURCE = {
    '../R15/src/train.py': '50046df2f59a5a99af6bdbc4993bc30099c628d11a8bc9c98ea260766d7fb8d1',
    '../R15/src/router.py': 'cd0c1870f27773f0a0d2b55b0f4a209425b5b407329b2dc8741c6ee687031278',
    '../R16/src/train16.py': 'c57d914c443a9f6a680cf897213ba87acc0002bff918add4dc36d862f11391a9',
    '../R16/src/model16.py': M.SOURCE_SHA,
    '../R16/src/gate16.py': '9bae21f7be54f10883a82613608cf4167ea87ff745ced11b8df6356c3e5b6d10',
    '../R17/src/learnio17.py': '6bacf9a6bba47a0e2eea976cba126f82631f9c5c67d2f461881dc94ce7cccbbd',
    '../R17/src/ridge17.py': 'da626bab6bc70ac2ef17896fe9518fbdc62d6a07da3bc4227e36c2d6ab788709',
}
for p, digest in SOURCE.items():
    M.require(M.sha(ROOT/p) == digest, 'unexpected training source ' + p)

# The verified R16 trainer is imported only in this isolated CPU process. Redirect its
# outputs to R20 and supply the GR1 head sizes and width for R15 population moments.
sys.path[:0] = [str(ROOT.parent/'R16/src'), str(ROOT.parent/'R15/src')]
import train16 as T
import train as train15
del sys.path[:2]
assert T.CODE == (ROOT.parent/'R16/src/train16.py').resolve()
assert train15.CODE == (ROOT.parent/'R15/src/train.py').resolve()
T.M = M
T.ROOT = ROOT
train15.WIDTH = M.WIDTH
LAMBDAS, TOL, NEAR, SCALE_FLOOR, WIDTH = (.01, .1, 1.), 1e-12, 1e-6, 1e-6, 65
PROTOCOL = 'plans/protocol.json'
MANIFEST = ['plans/demo.json', 'plans/demo.jsonl', 'plans/demo_split.jsonl']
DEMO = ['labels/train.npz', 'labels/dev.npz']
PROPOSE = ['plans/folds.json', 'plans/oof.npz', 'plans/oof.json', 'plans/missing_pairs.jsonl']
RECIPE = dict(seed=42, pair=True, selector=[M.WIDTH, 256, 128, 22], gate=[M.WIDTH+8, 64, 1],
    activation='SiLU', selector_epochs=4, gate_epochs=30, gate_patience=5, gate_metric='dev deployed MAE',
    optimizer='AdamW', lr=.0003, betas=[.9,.999], eps=1e-8, weight_decay=.01, bias_decay=0.,
    grad_clip=1., dtype='float32', batch=256, threads=4, device='cpu', deploy='CPU FP32 B1, one thread',
    selector_loss='(Huber(123)+19/3*sum(Huber(A)))/20, delta=1', folds=3,
    gate_loss='(e0 + eU + 1e-6) / train_mean * squared error',
    target='(e0 - eU) / (e0 + eU + 1e-6)', error='normalized continuous MAE [0:12,0:29]',
    weighted_ridge=dict(weight='equal tasks, equal roots per task, equal anchors per root',
        scale='train population FP64', scale_floor=SCALE_FLOOR, bias_penalty=0,
        grid=LAMBDAS, selection='max dev G, min split rate, max lambda', tolerance=TOL,
        diagnostic_only='dev fixed 123', output='FP32 Linear(64,1) CPU B1'),
    threshold=0., rule=M.RULE)
SELFTEST = False

def digest(x):
    return T.sha(T.canonical(x))

def hashes(paths):
    return {str(f): T.filehash(f) for f in paths}

def verify(files):
    for f, h in files.items():
        assert T.filehash(f) == h, ('signature changed',f)

def arrays(path, keys=None):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in (z.files if keys is None else keys)}

def csv_table(path, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    T.atomic(path, stream.getvalue().encode())

def signed(path, **fields):
    record = dict(**fields, status='PASS')
    record['signature'] = digest(record)
    T.lockjson(path, record)
    return record

def checked(path):
    record = T.read(path)
    assert record['status'] == 'PASS'
    assert record['signature'] == digest({k:v for k,v in record.items() if k!='signature'})
    verify(record['files'])
    return record

def label_receipts(kinds):
    if SELFTEST:
        return {}
    files={}
    for kind in kinds:
        plan='plans/labels-'+kind+'.json'
        receipt='checks/labels-'+kind+'.json'
        paths=T.read(plan)
        record=T.read(receipt)
        assert record['source']==digest(paths)
        assert record['sha']==T.filehash('labels/'+kind+'.npz')
        verify(paths)
        if kind=='fill':
            n=checked('checks/propose.json')['missing']
            assert record['count']==record['candidates']==n
        else:
            assert record['count']=={'train':30600,'dev':3360}[kind]
            assert record['candidates']=={'train':153000,'dev':70560}[kind]
        files.update(hashes([plan,receipt]))
    return files

def protocol():
    p = T.read(PROTOCOL)
    assert p['weight']['checkpoint_sha256'] == M.E_SHA and p['domain']=='robocasa_gr1'
    assert p['x_dim']==M.WIDTH and p['tasks']==24 and p['train_roots']==48 and p['dev_roots']==16
    assert p['execute']==12 and p['H']==32 and p['steps']==2 and p['d']==.5 and p['seed']==42
    assert p['lambda_grid']==list(LAMBDAS) and p['threshold']==0 and p['anchors']==3
    assert p['paths']==[list(x) for x in M.PATHS]
    return p

def source():
    code = {f'src/{name}': T.filehash(ROOT/'src'/name) for name in ('router_fit.py','router20.py')}
    return {**SOURCE, **code, **hashes([PROTOCOL])}

def prep():
    for d in ('plans', 'run', 'weights', 'results', 'checks', 'checkpoints', 'labels'):
        Path(d).mkdir(exist_ok=True)
    protocol()
    T.lockjson('plans/router_recipe.json', dict(recipe=RECIPE, source=source(), test=SELFTEST))

@contextlib.contextmanager
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode(), torch.autocast('cpu',enabled=False):
            yield
    finally:
        torch.set_num_threads(old)

def dataset():
    # Validate immutable plan ordering, trajectory isolation, and every sparse label id.
    meta = T.read(MANIFEST[0])
    assert meta['plan_sha256']==T.filehash(MANIFEST[1]) and meta['split_sha256']==T.filehash(MANIFEST[2])
    if not SELFTEST:
        assert meta['model_sha256']==M.E_SHA and meta['prefix']==12 and meta['horizon']==32
        assert meta['demo_episodes']=={'train':21600,'dev':2400}
    with open(MANIFEST[2]) as f:
        episodes=[json.loads(line) for line in f]
    groups={(r['task'],r['episode']):(r['split'],r['fold']) for r in episodes}
    assert len(groups)==len(episodes)
    with open(MANIFEST[1]) as f:
        windows=[json.loads(line) for line in f]
    assert len({r['id'] for r in windows})==len(windows)
    assert len({(r['task'],r['episode'],r['t']) for r in windows})==len(windows)
    assert all(groups[r['task'],r['episode']]==(r['split'],r['fold']) for r in windows)
    result=[]
    for split, path, size, count in [('train',DEMO[0],5,1275),('dev',DEMO[1],21,140)]:
        rows={str(r['id']):r for r in windows if r['split']==split}
        d=arrays(path,['x','task','ep','key','u','E']+(['fold'] if split=='train' else []))
        keys=d['key'].astype(str)
        n=len(keys)
        assert n==len(rows)==len(set(keys)) and set(keys)==set(rows)
        assert d['x'].dtype==np.float32 and d['x'].shape==(n,M.WIDTH) and np.isfinite(d['x']).all()
        assert d['E'].shape==d['u'].shape==(n,size) and d['u'].dtype.kind in 'iu'
        assert np.all(np.isfinite(d['E'])) and np.all(d['E']>=0)
        assert np.array_equal(d['u'],[rows[k]['paths'] for k in keys])
        for name, field in (('ep','episode'),('task','task'),('fold','fold')):
            if name in d:
                assert d[name].shape==(n,)
                assert np.array_equal(d[name].astype(str),[str(rows[k][field]) for k in keys]),name
        if not SELFTEST:
            assert n==24*count and np.array_equal(np.bincount(d['task'].astype(int)),[count]*24)
        d['key']=keys
        d['u']=d['u'].astype('int64')
        d['E']=d['E'].astype('float64')
        assert np.all(d['u'][:,:2]==[0,1]) and np.all(d['u']<=20)
        assert np.all(np.diff(np.sort(d['u'],axis=1),axis=1)>0) and np.all(d['u'][:,2:]>=2)
        if split=='train':
            assert set(d['fold'])=={0,1,2}
        else:
            assert np.all(d['u']==np.arange(21))
        e=d['E']
        d['y']=(e[:,:1]-e)/(e[:,:1]+e+1e-6)
        result.append(d)
    assert sum(len(d['key']) for d in result)==len(windows)
    return result

def config(tag, keys, files):
    gate=tag=='gate'
    return dict(tag=tag,head='gate' if gate else 'selector',pair=True,seed=42,epochs=30 if gate else 4,
        signature_source=source(),recipe=RECIPE,files=files,pytorch=str(torch.__version__),
        n=len(keys),order=digest(keys.astype(str).tolist()),test=SELFTEST)

def log_fit(t):
    assert t.s['step']==math.ceil(t.n/256)*t.s['epoch'] and t.s['cursor']==t.n
    csv_table('results/'+t.tag+'_epochs.csv',t.s['history'])
    rows=[dict(step=i+1,loss=v['loss'],lr=v['lr'][0],keys=v['keys']) for i,v in enumerate(t.s['batch_log'])]
    csv_table('results/'+t.tag+'_updates.csv',rows)
    return dict(tag=t.tag,config=t.sig,step=t.s['step'],n=t.n,epoch=t.s['epoch'],
                latest_sha256=T.filehash(t.latest),first=t.s['first'])

def fit_selector(d,index,tag,files):
    sample,stats=T.selector_data(d,index)
    assert stats['mean'].shape==stats['std'].shape==(M.WIDTH,)
    cfg=config(tag,d['key'][index],files)
    t=T.Fit(cfg,sample,stats).train()
    assert t.s['epoch']==4
    return t

def predict(model,stats,x):
    """Decision data is observations alone. Match CPU B1 invocation shape for every row."""
    X,P=M.tables()
    with one_thread():
        rows=[]
        for xx in torch.from_numpy(x).split(1):
            z=(xx-stats['mean'])/stats['std']
            rows.append(M.scores(model(z),X,P))
        a=torch.cat(rows)
        u,score,gap=M.propose(a)
        assert torch.equal(u,a.argmax(1)+1) and (gap>=0).all()
        return tuple(t.numpy() for t in (u,score,gap))

def propose_stage():
    receipts=label_receipts(('train','dev'))
    d,_=dataset()
    folds=d['fold'].astype(np.int64)
    T.lockjson('plans/folds.json',dict(source=hashes(MANIFEST),seed=42,
        windows=[[k,int(t),int(e),int(f)] for k,t,e,f in zip(d['key'],d['task'],d['ep'],folds)],
        fields=['key','task','episode','fold']))
    files={**receipts,**hashes(MANIFEST+DEMO+['plans/folds.json','plans/router_recipe.json'])}
    n=len(folds)
    oof=dict(key=d['key'],ep=d['ep'],fold=folds,u=np.zeros(n,np.int64),
             score=np.full(n,np.nan,np.float32),gap=np.full(n,np.nan,np.float32),
             model=np.zeros(n,dtype='S64'))
    models=[]
    for f in range(3):
        fit=np.flatnonzero(folds!=f)
        held=np.flatnonzero(folds==f)
        group=lambda ii:set(zip(d['task'][ii],d['ep'][ii]))
        assert len(held)>0 and not group(fit)&group(held)
        t=fit_selector(d,fit,'fold'+str(f),files)
        row=log_fit(t)
        models.append(dict(**row,held=len(held),fit_trajectories=len(group(fit)),held_trajectories=len(group(held))))
        u,score,gap=predict(t.net,t.stats,d['x'][held])
        oof['u'][held],oof['score'][held],oof['gap'][held],oof['model'][held]=u,score,gap,row['latest_sha256']
        del t
    assert np.isfinite(oof['score']).all() and np.isfinite(oof['gap']).all()
    assert np.all((oof['u']>0)&(oof['u']<=20))
    T.locknpz('plans/oof.npz',**oof)
    signed('plans/oof.json',files={**files,**hashes(['plans/oof.npz']+[f'checkpoints/fold{i}/latest.pt' for i in range(3)])},
           models=models,n=n)
    # Join only after the three held-out predictions and their provenance are durable.
    u=arrays('plans/oof.npz',['u'])['u']
    missing=np.flatnonzero(~(d['u']==u[:,None]).any(1))
    rows=[dict(index=int(i),key=str(d['key'][i]),u=int(u[i])) for i in missing]
    T.atomic('plans/missing_pairs.jsonl',b''.join(T.canonical(r)+b'\n' for r in rows))
    rec=signed('checks/propose.json',files=hashes(PROPOSE),n=n,missing=len(rows),reused=n-len(rows),
               counts=np.bincount(u,minlength=21).tolist(),steps=sum(m['step'] for m in models))
    print('OOF',rec,flush=True)

def final_stage():
    checked('checks/propose.json')
    oof=checked('plans/oof.json')
    d,_=dataset()
    t=fit_selector(d,np.arange(len(d['key'])),'final',oof['files'])
    path=t.path/'final.pt'
    T.hardlink(t.latest,path)
    signed('checks/final.json',files=hashes(['checkpoints/final/final.pt','checks/propose.json','plans/oof.json']),
           **log_fit(t))

def join(d,o):
    assert np.array_equal(o['key'],d['key']) and np.array_equal(o['fold'],d['fold'])
    rec=checked('checks/propose.json')
    ii,jj=np.where(d['u']==o['u'][:,None])
    assert len(set(ii))==len(ii)==rec['reused'] and (jj>0).all()
    reused=np.zeros(len(d['key']),bool)
    reused[ii]=True
    result=arrays('labels/fill.npz',['key','u','E'])
    positions={k:i for i,k in enumerate(d['key'])}
    j=np.array([positions[k] for k in result['key'].astype(str)],dtype=np.int64)
    assert np.array_equal(np.sort(j),np.flatnonzero(~reused))
    assert np.array_equal(o['u'][j],result['u']) and result['E'].shape==j.shape
    e=np.full(len(reused),np.nan)
    e[ii]=d['E'][ii,jj]
    e[j]=result['E']
    assert (e>=0).all() and np.isfinite(e).all()
    e0=d['E'][:,0]
    w=e0+e+1e-6
    target=(e0-e)/w
    weight=w/w.mean()
    assert np.isfinite(target).all() and np.all(weight>0) and abs(weight.mean()-1)<1e-12
    T.locknpz('results/gate_labels.npz',key=d['key'],u=o['u'],E=e,E0=e0,reused=reused,y=target,weight=weight)
    return target,weight,float(w.mean())

def gate_input(x,proposal,stats):
    u,score,gap=map(torch.from_numpy,proposal)
    z=(torch.from_numpy(x)-stats['mean'])/stats['std']
    inp=M.gate_input(z,u,score,gap,M.tables()[0],stats['mu'],stats['sd'])
    assert inp.shape==(len(x),M.WIDTH+8) and torch.isfinite(inp).all()
    assert torch.equal(inp[:,M.WIDTH:M.WIDTH+6],M.tables()[0][u-1])
    return inp

class GateFit(T.Fit):
    def validate(self):
        v=self.d['dev']
        with one_thread():
            gate=torch.cat([self.net(q)[:,0] for q in v['x'].split(1)])
            route=M.decide(v['u'],gate).numpy()
        e=float(v['E'][np.arange(len(route)),route].mean())
        return dict(error=e,counts=np.bincount(route,minlength=21).tolist(),min=float(gate.min()),max=float(gate.max()))

def publish(name,pkg,extra):
    stats={k:dict(shape=list(pkg[k].shape),sha256=T.sha(pkg[k].numpy().tobytes()))
           for k in ('mean','std','mu','sd','X','P')}
    spec=dict(name=name,recipe=RECIPE,protocol=protocol(),arrays=stats,source=source(),test=SELFTEST,**extra)
    signature=digest(spec)
    pkg=dict(pkg,signature=signature)
    path=Path('weights')/(name+'.pt')
    if path.exists():
        T.equal_state(pkg,T.read_pt(path))
    else:
        T.dump(path,pkg,True)
    h=T.filehash(path)
    info=dict(sha256=h,router_code=M.sha(M.__file__),signature=signature,rule=M.RULE,threshold=0.,
              E_sha256=M.E_SHA,R16_source_sha256=M.SOURCE_SHA,protocol_sha256=T.filehash(PROTOCOL),test=SELFTEST)
    T.lockjson(path.with_suffix('.json'),info)
    loaded=M.load_router(path)
    assert all(not p.requires_grad for p in loaded.parameters())
    return loaded,dict(**spec,signature=signature,router_sha256=h)

def gate_stage():
    receipts=label_receipts(('train','dev','fill'))
    checked('plans/oof.json')
    final=checked('checks/final.json')
    d,dev=dataset()
    o=arrays('plans/oof.npz')
    target,weight,mean_weight=join(d,o)
    ck=T.read_pt(Path('checkpoints/final/final.pt'))
    assert ck['epoch']==4 and ck['cursor']==len(d['key']) and ck['signature']==final['config']
    model=M.selector().eval().requires_grad_(False)
    model.load_state_dict(ck['model'])
    scalar=np.column_stack([o['score'],o['gap']]).astype('float64')
    stats=dict(**ck['stats'],mu=torch.tensor(scalar.mean(0),dtype=torch.float32),
               sd=torch.tensor(scalar.std(0).clip(1e-6),dtype=torch.float32),mean_weight=mean_weight)
    x=gate_input(d['x'],(o['u'],o['score'],o['gap']),stats)
    proposal=predict(model,stats,dev['x'])
    sample=dict(keys=d['key'].tolist(),x=x,y=torch.tensor(target,dtype=torch.float32),
                weight=torch.tensor(weight,dtype=torch.float32),
                dev=dict(x=gate_input(dev['x'],proposal,stats),u=torch.from_numpy(proposal[0]),E=dev['E']))
    files=hashes(MANIFEST+DEMO+PROPOSE+['checks/final.json','checks/propose.json','plans/router_recipe.json',
                 'checkpoints/final/final.pt','labels/fill.npz','results/gate_labels.npz'])
    files.update(receipts)
    t=GateFit(config('gate',d['key'],files),sample,stats).train()
    best=t.path/'best.pt'
    assert t.receipt(best)
    winner=min(t.s['history'],key=lambda a:a['error'])
    state=T.read_pt(best)
    assert winner['epoch']==state['epoch']==t.s['best_epoch'] and winner['error']==t.s['best_error']
    assert state['signature']==t.sig
    T.equal_state(stats,state['stats'])
    X,P=M.tables()
    pkg=dict(signature='',step=state['step'],epoch=state['epoch'],paths=M.PATHS,pairs=M.PAIRS,pair=True,
             selector=ck['model'],gate=state['model'],rule=M.RULE,X=X,P=P,
             **{k:stats[k] for k in ('mean','std','mu','sd')})
    files.update(hashes(['checkpoints/gate/best.pt','checkpoints/gate/latest.pt']))
    router,deploy=publish('initial',pkg,dict(files=files,selector_epoch=4,gate_epoch=state['epoch']))
    replay=run_b1(router,dev['x'])
    for name,values in zip(('u','score','gap'),proposal):
        assert np.array_equal(replay[name],values),name
    i=np.arange(len(dev['key']))
    r=replay['route']
    methods={}
    for name,a in [('P42',np.zeros_like(r)),('BS2-42',np.ones_like(r)),('Selector',proposal[0]),('Initial',r)]:
        methods[name]=dict(error=float(dev['E'][i,a].mean()),split_rate=float((a>0).mean()))
    assert methods['Initial']['error']==winner['error']
    T.locknpz('results/router_dev.npz',key=dev['key'],**replay)
    T.lockjson('plans/initial.json',deploy)
    more=hashes(['weights/initial.pt','weights/initial.json','plans/initial.json','results/router_dev.npz'])
    rec=signed('checks/gate.json',files={**files,**more},**log_fit(t),mean_weight=mean_weight,
               best_epoch=state['epoch'],best_error=winner['error'],history=t.s['history'],dev=methods,
               positive=int((target>0).sum()),negative=int((target<0).sum()),zero=int((target==0).sum()))
    print('GATE',rec['best_epoch'],rec['dev'],flush=True)

def run_b1(model,x):
    with one_thread():
        rows=[model.details(batch) for batch in torch.from_numpy(x).split(1)]
        return {k:torch.cat([r[k] for r in rows]).numpy() for k in rows[0]}

# R17/src/ridge17.py solve and choose, unchanged. The original imports have a
# hard-coded working directory and historical dataset, so both functions are vendored here.
def solve(state,d):
    assert int(state['updates'])==int(state['shards'])*3
    mu=state['mean'];sigma=np.sqrt(state['variance']);scale=np.maximum(sigma,SCALE_FLOOR)
    h=d['h'].astype(np.float64);q=d['q'];y=d['y'].astype(np.float64)
    Z=np.column_stack(((h-mu)/scale,np.ones(len(q))))
    A=state['gram'];rhs=state['rhs']
    assert np.allclose(A,Z.T@(q[:,None]*Z),rtol=2e-12,atol=2e-14)
    assert np.allclose(rhs,Z.T@(q*y),rtol=2e-12,atol=2e-14)
    assert abs(float(state['yty'])-q@np.square(y))<1e-13
    reg=np.eye(WIDTH);reg[-1,-1]=0
    rows=[]
    for lam in LAMBDAS:
        M=A+lam*reg
        theta=np.linalg.solve(M,rhs)
        resid=np.max(np.abs(M@theta-rhs))
        design=np.vstack((np.sqrt(q)[:,None]*Z,math.sqrt(lam)*reg[:64]))
        independent=np.linalg.lstsq(design,np.r_[np.sqrt(q)*y,np.zeros(64)],rcond=None)[0]
        diff=np.max(np.abs(theta-independent))
        assert resid<1e-11 and diff<1e-9,(lam,resid,diff)
        raw=theta.copy()
        raw[:64]/=scale
        raw[-1]-=raw[:64]@mu
        mse=q@np.square(Z@theta-y)
        penalty=lam*(theta[:64]@theta[:64])
        loss=mse+penalty
        fold_error=float(np.max(np.abs(Z@theta-(h@raw[:64]+raw[-1]))))
        assert fold_error<1e-8
        assert abs(loss-(theta@M@theta-2*rhs@theta+state['yty']))<1e-10
        if not y.any():assert np.all(theta==0) and np.all(raw==0)
        rows.append(dict(lam=lam,theta=theta,raw64=raw,raw32=raw.astype(np.float32),mse=mse,penalty=penalty,
                         loss=loss,residual=resid,lstsq_max_abs=diff,fold_error=fold_error))
    out={k:np.asarray([x[k] for x in rows]) for k in rows[0]}
    out.update(mean=mu,sigma=sigma,scale=scale,gram=A,rhs=rhs)
    assert all(np.isfinite(a).all() for a in out.values())
    return out


def choose(d,sol,pred):
    dev=d['split']=='dev';train=~dev
    assert pred.shape==(3,len(dev)) and pred.dtype==np.float32
    q=d['q'][dev];y=d['y'][dev]
    z=(d['h'].astype(np.float64)-sol['mean'])/sol['scale']
    rows=[]
    for i,lam in enumerate(LAMBDAS):
        raw=pred[i]
        a=raw[dev]>0
        G=math.fsum(q[a]*y[a])
        row={'lambda':lam,'G':G,'split_rate':math.fsum(q[a]),'wins':int(np.sum(a&(y>0))),
             'losses':int(np.sum(a&(y<0))),'accepted':int(a.sum())}
        row.update({k:float(sol[k][i]) for k in ('loss','mse','penalty','residual','lstsq_max_abs','fold_error')})
        ref=z@sol['theta'][i,:64]+sol['theta'][i,64]
        for s,w in [('train',train),('dev',dev)]:
            delta=np.abs(raw[w]-ref[w])
            row.update({s+'_max_export_error':float(delta.max()),s+'_mean_export_error':float(delta.mean()),
                s+'_near_zero64':int((np.abs(ref[w])<=NEAR).sum()),s+'_near_zero32':int((np.abs(raw[w])<=NEAR).sum()),
                s+'_decision_flips':int(np.sum((raw[w]>0)!=(ref[w]>0)))})
        rows.append(row)
    peak=max(r['G'] for r in rows)
    winner=min((i for i,r in enumerate(rows) if peak-r['G']<=TOL),key=lambda i:(rows[i]['split_rate'],-LAMBDAS[i]))
    for i,r in enumerate(rows):r['selected']=winner==i
    return rows,winner


def sim_data():
    s=arrays('labels/sim.npz')
    required=['split','task','root','anchor','x','h','u','gate','R','R0','R123']
    n=len(s['split'])
    for k in required:
        assert len(s[k])==n,k
        if k not in ('x','h'):
            assert s[k].shape==(n,),k
    assert s['x'].shape==(n,M.WIDTH) and s['h'].shape==(n,64)
    assert all(s[k].dtype==np.float32 and np.isfinite(s[k]).all() for k in ('x','h','gate'))
    assert s['u'].dtype.kind in 'iu' and np.isin(s['u'],range(1,21)).all()
    assert s['anchor'].dtype.kind in 'iu' and np.isin(s['anchor'],range(60)).all()
    assert s['task'].dtype.kind in 'iu' and np.isin(s['task'],range(24)).all()
    for k in ('split','root'):
        s[k]=s[k].astype(str)
    assert set(s['split'])=={'train','dev'}
    dev=s['split']=='dev'
    assert np.isin(s['R'],[0,1]).all() and np.isin(s['R0'],[0,1]).all()
    assert np.isin(s['R123'][dev],[0,1]).all() and np.all(s['R123'][~dev]==-1)
    same=dev&(s['u']==1)
    assert np.array_equal(s['R'][same],s['R123'][same])
    from collections import defaultdict
    roots=defaultdict(list)
    for i,k in enumerate(s['root']):
        roots[k].append(i)
    for k,idx in roots.items():
        assert len(idx)==3 and sorted(s['anchor'][idx]//20)==[0,1,2],k
        assert all(len(set(s[name][idx]))==1 for name in ('split','task','R0')),k
    y=s['R'].astype(np.int64)-s['R0'].astype(np.int64)
    q=np.zeros(n,np.float64)
    stats={}
    for split,expected in [('train',48),('dev',16)]:
        w=s['split']==split
        task_ids=np.unique(s['task'][w])
        assert len(task_ids)==(3 if SELFTEST else 24)
        for task in task_ids:
            m=w&(s['task']==task)
            keys,inv,counts=np.unique(s['root'][m],return_inverse=True,return_counts=True)
            assert len(keys)==((2 if split=='train' else 1) if SELFTEST else expected)
            q[m]=1./(len(task_ids)*len(keys)*counts[inv])
        assert abs(math.fsum(q[w])-1)<1e-13
        stats[split]=dict(anchors=int(w.sum()),roots=len(set(s['root'][w])),
            nonzero=int((y[w]!=0).sum()),nonzero_roots=len(set(s['root'][w&(y!=0)])),
            wins=int((y[w]>0).sum()),losses=int((y[w]<0).sum()),
            both_success=int(np.sum(w&(s['R']==1)&(s['R0']==1))),
            both_failure=int(np.sum(w&(s['R']==0)&(s['R0']==0))))
    initial=M.load_router('weights/initial.pt')
    replay=run_b1(initial,s['x'])
    for k in ('h','u','gate','scores','score','gap'):
        if k in s:
            assert np.array_equal(replay[k],s[k]),('initial B1 replay mismatch',k)
            if replay[k].dtype==np.float32:
                assert replay[k].tobytes()==s[k].tobytes(),k
    data={k:s[k] for k in ('split','task','root','anchor','h','u','gate','R','R0')}
    data.update(q=q,y=y)
    # The fixed split is separated before constructing the design matrix and held
    # out of the three-way dev choice. Only diagnostics below can read it.
    diagnostic=s['R123'][dev].astype(np.int64)-s['R0'][dev].astype(np.int64)
    return data,stats,diagnostic,s['x'],replay

def fit_ridge(d):
    train=d['split']=='train'
    t={k:d[k][train] for k in ('q','h','y')}
    h=t['h'].astype(np.float64)
    q=t['q']
    y=t['y'].astype(np.float64)
    # R17 three-pass accumulation in 64-row tiles. All 65 parameters are solved
    # on CPU. Saving each 64-row tile is unnecessary for these in-memory passes.
    ns=math.ceil(len(h)/64)
    state=dict(shards=ns,updates=0,mean=np.zeros(64),variance=np.zeros(64),
               gram=np.zeros((WIDTH,WIDTH)),rhs=np.zeros(WIDTH),yty=0.)
    for stage in range(3):
        for j in range(0,len(h),64):
            part=slice(j,j+64)
            x,w,v=h[part],q[part],y[part]
            if stage==0:
                state['mean']+=w@x
            elif stage==1:
                state['variance']+=w@np.square(x-state['mean'])
            else:
                z=(x-state['mean'])/np.maximum(SCALE_FLOOR,np.sqrt(state['variance']))
                z=np.column_stack((z,np.ones(len(z))))
                wz=z.T*w
                state['gram']+=wz@z
                state['rhs']+=wz@v
                state['yty']+=w@np.square(v)
            state['updates']+=1
    return solve(state,t)

def assign(layer,raw):
    assert raw.shape==(65,) and raw.dtype==np.float32
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(raw[None,:64]))
        layer.bias.copy_(torch.from_numpy(raw[64:]))

def score(d,sol):
    layer=torch.nn.Linear(64,1,dtype=torch.float32).eval().requires_grad_(False)
    rows=[]
    with one_thread():
        hidden=torch.from_numpy(d['h']).split(1)
        for raw in sol['raw32']:
            assign(layer,raw)
            out=torch.cat([layer(h)[:,0] for h in hidden]).numpy()
            assert out.dtype==np.float32 and np.isfinite(out).all()
            rows.append(out)
    return np.stack(rows)

def diagnostics(d,raw,y123):
    w=d['split']=='dev'
    y,q,roots=d['y'][w],d['q'][w],d['root'][w]
    all_on=np.ones(len(y),bool)
    out={}
    for name,use,response in [('P42',~all_on,y),('BS2-42',all_on,y123),('Selector',all_on,y),
                              ('Initial',d['gate'][w]>0,y),('R20',raw[w]>0,y)]:
        actual=use*response
        out[name]=dict(G=math.fsum(q*actual),wins=int((actual>0).sum()),losses=int((actual<0).sum()),
                       split_rate=math.fsum(q[use]),nonzero_roots=len(set(roots[actual!=0])))
    return out

def calibrate():
    initial_rec=checked('checks/gate.json')
    d,stats,y123,x,replay=sim_data()
    files=hashes(['labels/sim.npz','weights/initial.pt','weights/initial.json','plans/initial.json',
                  'checks/gate.json','plans/router_recipe.json'])
    sol=fit_ridge(d)
    pred=score(d,sol)
    rows,winner=choose(d,sol,pred)
    if not d['y'][d['split']=='train'].any():
        assert not pred.any() and winner==2 and np.all(sol['raw32']==0)
    selected=rows[winner]
    diagnostics_table=diagnostics(d,pred[winner],y123)
    assert diagnostics_table['R20']['G']==selected['G']
    assert diagnostics_table['R20']['split_rate']==selected['split_rate']
    T.locknpz('results/ridge_solutions.npz',**sol)
    T.locknpz('results/ridge_labels.npz',**d)
    T.locknpz('results/ridge_predictions.npz',score=pred,decision=np.where(pred>0,d['u'],0))
    csv_table('results/dev_selection.csv',rows)
    csv_table('results/dev_gain.csv',[dict(method=k,**v) for k,v in diagnostics_table.items()])
    files.update(hashes(['results/ridge_solutions.npz','results/ridge_labels.npz','results/ridge_predictions.npz',
                         'results/dev_selection.csv','results/dev_gain.csv']))
    pkg=T.read_pt(Path('weights/initial.pt'))
    raw=sol['raw32'][winner]
    pkg['gate']['2.weight']=torch.from_numpy(raw[None,:64].copy())
    pkg['gate']['2.bias']=torch.from_numpy(raw[64:].copy())
    extra=dict(files=files,lambda_selected=selected['lambda'],dev_selection=rows,
               dev_gain=diagnostics_table,simulation=stats,initial_signature=initial_rec['signature'],
               demonstration_files=initial_rec['files'],initial_gate_epoch=initial_rec['best_epoch'],
               selector_epoch=4,threshold=0.,rule=M.RULE,operator='CPU FP32 B1 nn.Linear(64,1)')
    router,deploy=publish('router',pkg,extra)
    old=M.load_router('weights/initial.pt')
    for k,v in router.state_dict().items():
        if k not in ('gate.2.weight','gate.2.bias'):
            assert torch.equal(v,old.state_dict()[k]),k
    final=run_b1(router,x)
    for k in ('scores','u','score','gap','h'):
        assert replay[k].tobytes()==final[k].tobytes(),k
    assert final['gate'].tobytes()==pred[winner].tobytes()
    assert np.array_equal(final['route'],np.where(pred[winner]>0,d['u'],0))
    T.lockjson('plans/deployment.json',deploy)
    files.update(hashes(['weights/router.pt','weights/router.json','plans/deployment.json']))
    signed('checks/fit.json',files=files,selected=selected,selection=rows,diagnostics=diagnostics_table,
           simulation=stats,replayed=len(x),frozen_tensors_verified=True,
           all_zero=stats['train']['nonzero']==0,one_sided=(stats['train']['wins']*stats['train']['losses']==0))
    print('CALIBRATED',selected,diagnostics_table,stats,flush=True)

def verify_only():
    assert T.canonical(T.read('plans/router_recipe.json'))==T.canonical(dict(recipe=RECIPE,source=source(),test=SELFTEST))
    for name in ['plans/oof.json','checks/propose.json','checks/final.json','checks/gate.json','checks/fit.json']:
        if not Path(name).exists():
            print('PENDING',name)
            return
        rec=checked(name)
        print('PASS',name,rec['signature'])
    for name in ('initial','router'):
        stem='deployment' if name=='router' else name
        spec=T.read('plans/'+stem+'.json')
        assert spec['signature']==digest({k:v for k,v in spec.items() if k not in ('signature','router_sha256')})
        info=T.read('weights/'+name+'.json')
        assert info['sha256']==spec['router_sha256'] and info['signature']==spec['signature']
        M.load_router('weights/'+name+'.pt')
    d,stats,y123,x,_=sim_data()
    sol=fit_ridge(d)
    pred=score(d,sol)
    rows,winner=choose(d,sol,pred)
    assert rec['selected']==rows[winner] and rec['selection']==rows and rec['simulation']==stats
    assert rec['diagnostics']==diagnostics(d,pred[winner],y123)
    deployed=run_b1(M.load_router('weights/router.pt'),x)
    assert pred[winner].tobytes()==deployed['gate'].tobytes()
    print('PASS verified B1 deployment',len(x),rows[winner],flush=True)

def test_restart():
    d,_=dataset()
    fit=np.flatnonzero(d['fold']!=0)
    idx=np.resize(fit,611)
    sample,stats=T.selector_data(d,idx)
    cfg=config('fold0',d['key'][idx],{})
    with tempfile.TemporaryDirectory(dir=T.ROOT,prefix='restart_') as directory:
        for mode in ('full','split'):
            work=Path(directory)/mode
            t=T.Fit(cfg,sample,stats,work)
            t.update()
            if mode=='split':
                (work/'.interrupted').write_bytes(t.latest.read_bytes()[:512])
                t=T.Fit(cfg,sample,stats,work)
                t.resume()
                assert t.s['step']==1 and t.s['cursor']==256
            t.update()
            t.update()
        T.equal_state(*(T.read_pt(Path(directory)/mode/'latest.pt') for mode in ('full','split')))
    print('SELFTEST mid-epoch resume identical after 1+2 updates',flush=True)

def selftest():
    """Tiny deterministic CPU exercise. No physical actions, official scenes or real progress."""
    global SELFTEST
    SELFTEST=True
    tmp=Path(tempfile.mkdtemp(dir=ROOT/'tmp',prefix='router_test_'))
    T.ROOT=tmp
    os.chdir(tmp)
    print('TEST ONLY',tmp,flush=True)
    Path('plans').mkdir()
    T.atomic(PROTOCOL,(ROOT/PROTOCOL).read_bytes())
    prep()
    rng=np.random.default_rng(42)
    windows=[]
    episodes=[]
    for split,n_ep in [('train',9),('dev',2)]:
        for t in range(3):
            for e in range(n_ep):
                fold=e%3 if split=='train' else -1
                meta=dict(task=t,episode=(e if split=='train' else e+9),fold=fold,split=split)
                episodes.append(meta)
                for j in range(3):
                    paths=[0,1]+rng.choice(np.arange(2,21),3,replace=False).tolist() if split=='train' else list(range(21))
                    windows.append(dict(**meta,id=len(windows),t=12*j,paths=paths))
        selected=[r for r in windows if r['split']==split]
        n=len(selected)
        grab=lambda k:np.asarray([r[k] for r in selected])
        T.locknpz('labels/'+split+'.npz',key=grab('id').astype(str),ep=grab('episode'),fold=grab('fold'),
                  task=grab('task'),u=grab('paths'),E=rng.random(grab('paths').shape),
                  x=rng.normal(size=(n,M.WIDTH)).astype('float32'))
    for f,rows in zip(MANIFEST[1:],(windows,episodes)):
        T.atomic(f,b''.join(T.canonical(r)+b'\n' for r in rows))
    T.lockjson(MANIFEST[0],dict(plan_sha256=T.filehash(MANIFEST[1]),split_sha256=T.filehash(MANIFEST[2])))
    test_restart()
    propose_stage()
    final_stage()
    missing=[json.loads(line) for line in Path(PROPOSE[-1]).read_text().splitlines()]
    T.locknpz('labels/fill.npz',key=np.array([r['key'] for r in missing]),u=np.array([r['u'] for r in missing]),
              E=rng.random(len(missing)))
    gate_stage()
    # Repeat full first-stage training from immutable per-head checkpoints.
    propose_stage()
    final_stage()
    gate_stage()
    router=M.load_router('weights/initial.pt')
    roots=[]
    for split,m in [('train',2),('dev',1)]:
        for task in range(3):
            for j in range(m):
                base=int(rng.integers(2))
                for anchor in (7,21,56):
                    roots.append(dict(split=split,task=task,root=f'{split}/{task}/{j}',anchor=anchor,R0=base))
    s={k:np.array([r[k] for r in roots]) for k in roots[0]}
    x=rng.normal(size=(len(roots),M.WIDTH)).astype(np.float32)
    s.update(run_b1(router,x),x=x,R=rng.integers(2,size=len(roots)))
    s['R123']=np.where(s['split']=='train',-1,np.where(s['u']==1,s['R'],rng.integers(2,size=len(roots))))
    T.locknpz('labels/sim.npz',**s)
    calibrate()
    calibrate()
    verify_only()
    d=arrays('results/ridge_labels.npz')
    d['y'][:]=0
    sol=fit_ridge(d)
    pred=score(d,sol)
    rows,i=choose(d,sol,pred)
    assert i==2 and (pred==0).all() and rows[i]['split_rate']==0.
    a=torch.full((1,20),-2.)
    u,_,gap=M.propose(a)
    assert u.item()==1 and gap.item()==0 and M.decide(u,torch.zeros(1)).item()==0
    for bad in [float('nan'),float('inf'),-float('inf')]:
        try:
            M.decide(u,torch.tensor([bad]))
        except RuntimeError:
            pass
        else:
            raise AssertionError('nonfinite accepted')
    print('SELFTEST PASS',tmp,flush=True)

def main():
    parser=argparse.ArgumentParser()
    methods=dict(propose=propose_stage,final=final_stage,gate=gate_stage,calibrate=calibrate)
    parser.add_argument('stage',choices=[*methods,'verify','selftest'])
    stage=parser.parse_args().stage
    M.require(__debug__ and Path.cwd()==ROOT and ROOT.name=='R20','source Agent/R20/env.sh first')
    T.setup(T.CPU)
    if stage=='selftest':
        return selftest()
    if stage=='verify':
        return verify_only()
    with open('state/router_'+stage+'.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prep()
        methods[stage]()

if __name__=='__main__':
    main()
