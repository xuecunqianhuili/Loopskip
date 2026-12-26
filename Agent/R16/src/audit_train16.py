"""Independent read-only audit for the frozen R16 training and selection artifacts.
No import of the proposal, training, diagnosis, deployment or label code. No updates.
"""
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import csv
import io
import json
import math
import os
import sys
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
R15=ROOT.parent/'R15'
R12=ROOT.parent/'R12A/plans'
SUITES=['libero_spatial','libero_object','libero_goal','libero_10']
MASKS=[()]+list(combinations(range(1,7),3))
PAIRS=list(combinations(range(1,7),2))
X=torch.tensor([[int(i in m) for i in range(1,7)] for m in MASKS[1:]],dtype=torch.float32)
# For 3-of-6, residual = 0.3 if the pair lies on the same side of the split,
# otherwise -0.2. Verify this closed form independently of the saved pseudoinverse.
P=torch.tensor([[.3 if ((i in m)==(j in m)) else -.2 for i,j in PAIRS] for m in MASKS[1:]])
D=np.c_[np.ones(20),X.numpy()]
JOINT=np.array([[i in m and j in m for i,j in PAIRS] for m in MASKS[1:]],float)
assert np.allclose(D.T@P.double().numpy(),0,atol=2.e-7)
assert np.array_equal((JOINT-D@np.linalg.lstsq(D,JOINT,rcond=None)[0]).astype('float32'),P.numpy())


def sha(x):
    return sha256(x).hexdigest()


def encode(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def raw(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)


def eq(a,b):
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and torch.equal(a,b)
    elif isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:eq(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for i,j in zip(a,b):eq(i,j)
    else:assert a==b


def close(a,b):
    if a is None or b is None:assert a==b
    else:assert math.isclose(float(a),float(b),rel_tol=1.e-12,abs_tol=1.e-14),(a,b)


def label_sample(k):
    r=[0,1]
    rest=list(range(2,21))
    i=0
    while len(r)<5:
        value=int.from_bytes(sha256(b'R15/42/'+bytes(k)+i.to_bytes(4,'big')).digest(),'big')
        i+=1
        if value<(1<<256)-(1<<256)%len(rest):r.append(rest.pop(value%len(rest)))
    return r


def input_rows():
    proof=read('checks/audit.json')
    for f,h in proof['files'].items():assert digest(f)==h,f
    ep=pq.read_table(R12/'episodes.parquet',use_threads=False).to_pylist()
    assert len(ep)==len(set(e['trajectory_sha256'] for e in ep))==1712
    bykey={e['episode_key']:e for e in ep}
    assert len(bykey)==1712
    table=pq.read_table(R12/'windows.parquet',columns=['episode_key','key_sha256','split','task_id','suite','row'],
                        use_threads=False).to_pylist()
    assert len(table)==len(set(w['key_sha256'] for w in table))==33970
    manifest=read(R15/'checks/labels.json')
    assert manifest['status']=='PASS' and manifest['signature']==read(R15/'checks/label_gate.json')['signature']
    split={}
    for k,n,m in [('train',30598,1542),('dev',3372,170)]:
        d=raw('cache/'+k+'.npz')
        split[k]=d
        rows=[w for w in table if w['split']==k]
        assert len(rows)==n and len(set(d['ep']))==m
        assert np.array_equal(d['row'],[w['row'] for w in rows])
        assert np.array_equal(d['key'].astype(str),[w['key_sha256'] for w in rows])
        assert np.array_equal(d['ep'].astype(str),[w['episode_key'] for w in rows])
        assert np.array_equal(d['task'],[10*SUITES.index(w['suite'])+w['task_id'] for w in rows])
        assert len(set(d['task']))==40
        assert all(bykey[str(e)]['split']==k for e in d['ep'])
        assert np.array_equal(d['batch']*4+d['slot'],np.arange(n))
        assert np.all(np.isfinite(d['x'])) and d['x'].shape==(n,7176) and d['x'].dtype==np.float32
        if k=='train':assert np.array_equal(d['u'],[label_sample(key) for key in d['key']])
        else:assert np.all(d['u']==np.arange(21))
        e=d['E6']+.1*d['Eg']
        assert np.array_equal(e,d['E']) and np.isfinite(e).all()
        assert np.allclose(d['y'],(e[:,:1]-e)/(e+e[:,:1]+1.e-6),rtol=0,atol=1.e-14)
        cursor=0
        for f,h in sorted(manifest['files'].items()):
            if Path(f).parent.name!=k:continue
            assert digest(R15/f)==h
            with np.load(R15/f) as batch:
                assert not batch['smoke'] and str(batch['signature'])==manifest['signature']
                size=len(batch['key'])
                for name in ('row','key','x','task','u','E6','Eg','E','y'):
                    assert np.array_equal(d[name][cursor:cursor+size],batch[name]),(k,f,name)
                cursor+=size
        assert cursor==n
    assert set(split['train']['ep']).isdisjoint(set(split['dev']['ep']))
    print('Raw train/dev trajectory and accepted shard signatures verified',flush=True)
    return split['train'],split['dev']


def projection(d):
    rec=read('plans/selector_choice.json')
    fallback=[]
    for name,A in [('single',D),('second',np.c_[D,JOINT])]:
        # Projection by a rank-revealing SVD. The projection is only an oracle on dev.
        u,s,_=np.linalg.svd(A,full_matrices=False)
        b=u[:,s>1.e-10]
        fit=d['y'][:,1:]@b@b.T
        uid=fit.argmax(1)+1
        e=d['E'][np.arange(len(uid)),uid]
        oracle=np.minimum(e,d['E'][:,0])
        close(rec[name]['fallback'],oracle.mean())
        close(rec[name]['direct'],e.mean())
        assert b.shape[1]==rec[name]['rank']
        fallback.append(oracle)
    change=fallback[0]-fallback[1]
    close(change.mean(),rec['delta'])
    rng=np.random.default_rng(16042)
    sums=np.zeros(2000)
    sizes=np.zeros(2000,dtype=int)
    for task in range(40):
        keys=np.unique(d['ep'][d['task']==task])
        mask=[np.where(d['ep']==k)[0] for k in keys]
        draw=rng.integers(len(keys),size=(2000,len(keys)))
        sums+=np.array([change[i].sum() for i in mask])[draw].sum(1)
        sizes+=np.array([len(i) for i in mask])[draw].sum(1)
    lo,hi=np.percentile(sums/sizes,[2.5,97.5])
    close(lo,rec['ci95'][0])
    close(hi,rec['ci95'][1])
    assert rec['pair']==bool(change.mean()>0 and lo>0)
    return rec['pair']


def fold_audit(d):
    p=read('plans/folds.json')
    assert p['seed']==42 and p['sha256']==sha(encode(p['windows']))
    rng=np.random.default_rng(42)
    assignment={}
    for task in range(40):
        eps=sorted(set(d['ep'][d['task']==task]))
        order=rng.permutation(len(eps))
        for fold in range(3):
            for pos in order[fold::3]:
                assignment[eps[pos]]=dict(task=task,fold=fold)
    assert assignment==p['episodes'] and len(assignment)==1542
    expected=np.array([assignment[ep]['fold'] for ep in d['ep']])
    assert p['windows']==[[k.decode(),str(e),int(f)] for k,e,f in zip(d['key'],d['ep'],expected)]
    return expected


def restart(name,sig):
    p=read('checks/restart_'+name+'.json')
    assert p['status']=='PASS' and p['steps']==6 and len(set(p['pids']))==3
    assert p['signature']==sig and p['interrupted_temp_ignored']
    folder=Path(p['path'])
    assert ROOT/'review' in folder.resolve().parents
    assert (folder/'split/.interrupted.tmp').stat().st_size==4096
    for file in ['previous.pt','latest.pt']+(['best.pt'] if name=='gate' else []):
        ck=load(folder/'split'/file)
        eq(ck,load(folder/'full'/file))
        assert ck['sandbox'] and ck['signature']==sig
        if file=='latest.pt':assert ck['step']==6 and len(ck['batch_log'])==6


def moments(x,idx,stats):
    for j in range(0,7176,120):
        columns=slice(j,j+120)
        a=x[idx,columns].astype('float64')
        m=np.sum(a,axis=0)/len(idx)
        sd=(np.sum((a-m)**2,axis=0)/len(idx))**.5
        assert np.array_equal(stats['mean'].numpy()[columns],m.astype('float32'))
        assert np.array_equal(stats['std'].numpy()[columns],np.maximum(1.e-6,sd).astype('float32'))


def checkpoint(path):
    h=digest(path)
    meta=read(path.parent/'verified'/(h+'.json'))
    assert meta['sha256']==h and not meta['sandbox']
    ck=load(path)
    assert ck['signature']==meta['signature']==sha(encode(ck['config'])) and not ck['sandbox']
    assert ck['step']==meta['step']
    return ck


def validate_fit(tag,d,idx,pair):
    folder=Path('checkpoints')/tag
    ck=checkpoint(folder/'latest.pt')
    cfg=ck['config']
    status=read('run/'+tag+'.json')
    assert status['status']=='TRAINED' and status['step']==ck['step']
    assert status['first']==ck['first'] and ck['first']['grad_norm']>0 and ck['first']['delta_norm']>0
    assert min(ck['first']['output_grad'])>0 and not ck['first']['F5_loaded']
    assert read(folder/'config.json')==dict(config=cfg,sandbox=False,signature=ck['signature'])
    assert cfg['tag']==tag and cfg['pair']==pair and cfg['seed']==42
    assert cfg['batch']==256 and cfg['device']=='cpu' and cfg['threads']==4 and cfg['dtype']=='float32'
    assert cfg['optimizer']=='AdamW' and cfg['grad_clip']==1 and cfg['eps']==1.e-8
    assert cfg['lr']==.0003 and cfg['betas']==[.9,.999] and cfg['weight_decay']==.01 and cfg['bias_decay']==0
    assert cfg['code']==digest('src/train16.py') and cfg['model_code']==digest('src/model16.py')
    assert cfg['helper']==digest(R15/'src/train.py')
    assert cfg['folds']==digest('plans/folds.json') and cfg['choice']==digest('plans/selector_choice.json')
    assert cfg['source']==read('checks/audit.json')['files']['cache/train.npz']
    assert all(digest(k)==v for k,v in cfg['extra'].items())
    n=len(idx)
    assert cfg['n']==n and cfg['keys']==sha(d['key'][idx].tobytes())
    gate=tag=='gate'
    assert cfg['architecture']==([7184,64,1] if gate else [7176,256,128,22 if pair else 7])
    assert cfg['epochs']==(30 if gate else 4) and (gate or ck['epoch']==4)
    assert ck['cursor']==n and ck['epoch']==len(ck['history'])<=cfg['epochs']
    if not gate:moments(d['x'],idx,ck['stats'])
    rng=torch.Generator().manual_seed(42)
    steps=math.ceil(n/256)
    assert ck['step']==steps*ck['epoch']==len(ck['batch_log'])
    for j in range(1,ck['epoch']+1):
        snap=checkpoint(folder/f'epoch_{j:02d}.pt')
        assert snap['signature']==ck['signature'] and snap['step']==steps*j and snap['cursor']==n
        assert snap['epoch']==j and snap['history']==ck['history'][:j]
        perm=torch.randperm(n,generator=rng)
        assert torch.equal(snap['perm'],perm) and torch.equal(snap['rng']['shuffle'],rng.get_state())
        for b,chunk in enumerate(perm.split(256)):
            batch=ck['batch_log'][(j-1)*steps+b]
            # Every observed batch key must be derivable from this fold's fit rows.
            keys=d['key'][idx[chunk.numpy()]].astype(str).tolist()
            assert batch['keys']==sha(encode(keys)) and batch['lr']==[.0003,.0003]
            assert math.isfinite(batch['loss'])
        groups=snap['optimizer']['param_groups']
        assert [g['weight_decay'] for g in groups]==[.01,0.]
        assert all(g['lr']==.0003 and list(g['betas'])==[.9,.999] and g['eps']==1.e-8 for g in groups)
        assert len(snap['optimizer']['state'])==len(ck['model'])
        assert all(int(v['step'])==snap['step'] for v in snap['optimizer']['state'].values())
        assert all(a.dtype==torch.float32 and torch.isfinite(a).all() for a in snap['model'].values())
    assert digest(folder/'latest.pt')==digest(folder/('epoch_%02d.pt'%ck['epoch']))
    for name in ('previous.pt','step_000001.pt','step_000100.pt'):
        c=checkpoint(folder/name)
        assert c['signature']==ck['signature']
        if name.startswith('step_'):assert c['step']==int(name[5:-3])
    if tag in ('fold0','gate'):restart('gate' if gate else 'selector',ck['signature'])
    print(tag,'verified every batch key, state and cursor',ck['step'],flush=True)
    return ck


def logits(x,state):
    for j in range(0,len(state),2):
        x=F.linear(x,state[str(j)+'.weight'],state[str(j)+'.bias'])
        if j+2<len(state):x=F.silu(x)
    return x


def norm(x,ck):
    return (torch.from_numpy(x)-ck['stats']['mean'])/ck['stats']['std']


def table(z):
    out=z[:,6:7]+(z[:,:6]-z[:,:6].mean(1,keepdim=True))@X.T
    if z.shape[1]>7:out+=z[:,7:]@P.T
    assert torch.isfinite(out).all()
    return out


def blind(x,ck):
    a=torch.cat([table(logits(norm(batch,ck),ck['model']))
                 for batch in np.array_split(x,math.ceil(len(x)/256))])
    order=torch.argsort(a,dim=1,descending=True,stable=True)
    u,v=order[:,0],order[:,1]
    i=torch.arange(len(u))
    return (u+1).numpy(),a[i,u].numpy(),(a[i,u]-a[i,v]).numpy()


def initial_loss(d,ck,idx,gate_input=None,targets=None):
    # Independent first-batch forward only. No optimizer or backward pass.
    n=len(idx)
    i=idx[torch.randperm(n,generator=torch.Generator().manual_seed(42)).numpy()[:256]]
    torch.manual_seed(42)
    x=norm(d['x'][i],ck) if gate_input is None else gate_input[i]
    arch=ck['config']['architecture']
    for j,(a,b) in enumerate(zip(arch,arch[1:])):
        x=nn.Linear(a,b)(x)
        if j<len(arch)-2:x=F.silu(x)
    if gate_input is None:
        y=torch.tensor(d['y'][i,1:],dtype=torch.float32)
        err=(table(x)[torch.arange(len(x))[:,None],d['u'][i,1:]-1]-y).abs()
        h=torch.where(err<=1,err.square()*.5,err-.5)
        value=(h[:,0]+h[:,1:].sum(1)*(19./3.)).div(20).mean()
    else:
        y,w=targets
        value=((x[:,0]-torch.tensor(y[i],dtype=torch.float32))**2*torch.tensor(w[i],dtype=torch.float32)).mean()
    assert abs(float(value)-ck['first']['loss'])<1.e-8


def selector_audit(d,pair):
    fold=fold_audit(d)
    o=raw('plans/oof.npz')
    assert np.array_equal(o['key'],d['key']) and np.array_equal(o['ep'],d['ep'])
    assert np.array_equal(o['fold'],fold) and np.all((o['u']>=1)&(o['u']<=20))
    rec=read('checks/propose.json')
    frozen=read('plans/oof.json')
    assert rec['status']=='PASS' and all(rec[k]==v for k,v in frozen.items())
    assert frozen.pop('signature')==sha(encode(frozen))
    assert frozen['folds']==digest('plans/folds.json') and frozen['sha256']==digest('plans/oof.npz')
    steps=0
    for f in range(3):
        fit,held=np.where(fold!=f)[0],np.where(fold==f)[0]
        assert set(d['ep'][fit]).isdisjoint(set(d['ep'][held]))
        tag=f'fold{f}'
        ck=validate_fit(tag,d,fit,pair)
        initial_loss(d,ck,fit)
        h=digest(f'checkpoints/{tag}/latest.pt')
        steps+=ck['step']
        assert rec['models'][str(f)]==dict(fit=len(fit),held=len(held),step=ck['step'],sha256=h,signature=ck['signature'])
        assert np.all(o['model'][held]==h.encode())
        reconstructed=blind(d['x'][held],ck)
        for name,a in zip(('u','score','gap'),reconstructed):assert np.array_equal(o[name][held],a),name
    assert o['u'].shape==(30598,)
    missing=np.flatnonzero((o['u'][:,None]!=d['u']).all(1))
    plan=[json.loads(x) for x in Path('plans/missing_pairs.jsonl').read_text().splitlines()]
    assert [r['index'] for r in plan]==missing.tolist()
    assert rec['missing']==len(plan) and rec['reused']==30598-len(plan)
    assert rec['missing_sha256']==digest('plans/missing_pairs.jsonl')
    for r,i in zip(plan,missing):
        assert r['key']==d['key'][i].decode() and r['u']==o['u'][i]
        assert (r['batch'],r['slot'],r['row'])==(i//4,i%4,d['row'][i])
    final=validate_fit('final',d,np.arange(30598),pair)
    initial_loss(d,final,np.arange(30598))
    assert digest('checkpoints/final/latest.pt')==read('checks/final.json')['sha256']==digest('checkpoints/final/final.pt')
    print('All blind proposals independently reproduced, missing',len(plan),flush=True)
    return o,final,steps


def decompose(d,decision,proposal,proof):
    E=d['E']
    i=np.arange(len(E))
    chosen=E[i,decision]
    p=E[i,proposal]
    split=decision!=0
    perfect=E.min(1)
    baseline=E[:,0]
    oracle_split=E[:,1:].min(1)
    values={'switch':chosen-np.minimum(p,baseline),'proposal':np.minimum(p,baseline)-perfect,
            'missed':np.where(split,0,baseline-perfect),
            'false_open':np.where(split,oracle_split-perfect,0),
            'combination':np.where(split,chosen-oracle_split,0)}
    assert np.all(decision[split]==proposal[split])
    for names in [('missed','false_open','combination'),('switch','proposal')]:
        assert np.allclose(sum(values[k] for k in names),chosen-perfect,rtol=0,atol=1.e-14)
    for name,a in values.items():
        assert np.all(a>=0)
        for part in ['all']+SUITES:
            sel=(i>=0) if part=='all' else (d['task']//10==SUITES.index(part))
            block=proof[part]
            v=a[sel]
            assert block['n']==len(v) and block['split']==int(split[sel].sum())
            detail=block['terms'][name]
            assert detail['n']==int((v>0).sum())
            close(detail['mean'],v.mean())
            close(detail['conditional'],v[v>0].mean() if np.any(v>0) else None)
            denom=(chosen-perfect)[sel].sum()
            close(detail['share'],v.sum()/denom if denom else None)
            close(block['gap'],(chosen-perfect)[sel].mean())


def gate_audit(d,dev,o,final,pair):
    rec=read('checks/gate.json')
    joined=raw('cache/gate_labels.npz')
    fill=read('checks/fill.json')
    assert fill['status']=='PASS' and fill['joined_sha256']==digest('cache/gate_labels.npz')
    assert np.array_equal(joined['key'],d['key']) and np.array_equal(joined['u'],o['u'])
    assert np.array_equal(joined['E0'],d['E'][:,0]) and np.array_equal(joined['E'],joined['E6']+.1*joined['Eg'])
    assert np.array_equal(joined['reused'],(o['u'][:,None]==d['u']).any(1))
    idx=np.arange(30598)
    ck=validate_fit('gate',d,idx,pair)
    assert ck['history']==rec['history'] and ck['step']==rec['step']
    assert rec['latest_sha256']==digest('checkpoints/gate/latest.pt')
    assert rec['dev_proposals_recomputed_each_epoch'] and 5<len(ck['history'])<=30
    stats=ck['stats']
    for k in ('mean','std'):eq(stats[k],final['stats'][k])
    scalar=np.column_stack([o['score'],o['gap']]).astype('float64')
    assert np.array_equal(stats['mu'].numpy(),scalar.mean(axis=0).astype('float32'))
    assert np.array_equal(stats['sd'].numpy(),scalar.std(axis=0).clip(1.e-6).astype('float32'))
    w=joined['E0']+joined['E']+1.e-6
    y=(joined['E0']-joined['E'])/w
    assert w.mean()==rec['mean_weight']==stats['mean_weight']
    for k,a in [('positive',y>0),('negative',y<0),('zero',y==0)]:assert rec[k]==int(a.sum())
    def gate_inputs(x,u,score,gap):
        scalar=torch.from_numpy(np.column_stack([score,gap]))
        return torch.cat([norm(x,final),X[u-1],(scalar-stats['mu'])/stats['sd']],1)
    train=gate_inputs(d['x'],o['u'],o['score'],o['gap'])
    initial_loss(d,ck,idx,train,(y,w/w.mean()))
    del train
    u,score,gap=blind(dev['x'],final)
    x=gate_inputs(dev['x'],u,score,gap)
    best=None
    for j,row in enumerate(ck['history'],start=1):
        path=Path('checkpoints/gate')/f'epoch_{j:02d}.pt'
        epoch=checkpoint(path)
        eq(epoch['stats'],stats)
        gate=torch.cat([logits(chunk,epoch['model']) for chunk in x.split(256)]).flatten().numpy()
        assert np.isfinite(gate).all()
        route=np.where(gate>0,u,0)
        error=dev['E'][np.arange(len(u)),route].mean()
        assert row['epoch']==j and row['step']==120*j and row['error']==error
        assert row['min']==gate.min() and row['max']==gate.max()
        assert row['counts']==np.bincount(route,minlength=21).tolist()
        if best is None or error<best[0]:best=(error,j,route,gate,digest(path))
        assert (epoch['best_error'],epoch['best_epoch'],epoch['bad'])==(best[0],best[1],j-best[1])
        assert j-best[1]<5 or j==len(ck['history'])
    err,ep,route,gate,h=best
    assert ck['epoch']==30 or ck['epoch']==ep+5
    assert rec['best_error']==err and rec['best_epoch']==ep and rec['sha256']==h==digest(rec['path'])
    assert rec['sha256']==digest('checkpoints/gate/best.pt')
    chosen=checkpoint(Path('checkpoints/gate/best.pt'))
    saved=raw('results/offline_dev.npz')
    for k,val in dict(key=dev['key'],proposal=u,decision=route,gate=gate,gap=gap,score=score).items():
        assert np.array_equal(saved[k],val),k
    return chosen,u,route,ck['step']


def offline(dev,u,r):
    report=read('results/offline.json')
    assert report['dev_only'] and report['dev_ids']==r.tolist() and report['proposal_ids']==u.tolist()
    E=dev['E']
    i=np.arange(len(E))
    delta=E[:,0]-E[i,u]
    assert report['history']==read('checks/gate.json')['history']
    close(report['actual_gain'],np.where(r>0,delta,0).mean())
    close(report['available_gain'],np.maximum(delta,0).mean())
    for k,mask in [('accepted',r>0),('rejected',r==0)]:
        s=delta[mask]
        assert report[k]['n']==len(s) and report[k]['win']==(s>0).sum() and report[k]['loss']==(s<0).sum()
        close(report[k]['mean_delta'],s.mean() if len(s) else None)
    cases=dict(P42=i*0,R15=dev['r15'],R16=r,Selector=u,perfect_switch=u*(delta>0),dev_oracle=E.argmin(1))
    cases['BS2-42']=i*0+1
    rows={z['method']:z for z in csv.DictReader(io.StringIO(Path('results/offline.csv').read_text()))}
    assert set(rows)==set(report['methods'])==set(cases)
    for method,path in cases.items():
        for q in ('E','E6','Eg','n','split','split_rate'):
            expected={'n':len(i),'split':int(np.count_nonzero(path)),'split_rate':float((path!=0).mean())}
            val=expected[q] if q in expected else dev[q][i,path].mean()
            assert report['methods'][method][q]==val==float(rows[method][q])
    assert report['best_error']==report['methods']['R16']['E']
    for row in report['counts']:
        assert int((u==row['u']).sum())==row['proposed'] and int((r==row['u']).sum())==row['accepted']
    decompose(dev,r,u,report['decomposition'])
    decompose(dev,dev['r15'],dev['u15'],read('results/diagnosis.json'))
    return report


def deployment(ck,best,report):
    deploy=read('plans/deployment.json')
    h=digest('weights/router.pt')
    assert h==deploy['router_sha256']==report['router_sha256']==read('weights/router.json')['sha256']
    assert deploy['signature']==sha(encode({k:v for k,v in deploy.items() if k not in ('router_sha256','signature')}))
    assert all(digest(p)==v for p,v in deploy['source'].items())
    assert deploy['selector_sha256']==digest('checkpoints/final/final.pt')
    assert deploy['gate_sha256']==digest('checkpoints/gate/best.pt')
    assert deploy['selector_epoch']==4 and deploy['gate_epoch']==best['epoch']==report['best_epoch']
    bundle=load('weights/router.pt')
    assert bundle['signature']==deploy['signature']==report['signature']
    assert bundle['paths']==MASKS and bundle['pairs']==PAIRS and bundle['pair']==report['pair']
    eq(bundle['selector'],ck['model'])
    eq(bundle['gate'],best['model'])
    for k,v in dict(X=X,P=P,**{k:best['stats'][k] for k in ('mean','std','mu','sd')}).items():
        eq(v,bundle[k])
        assert sha(v.numpy().tobytes())==deploy['array_sha256'][k]
    p=deploy['protocol']
    assert p==bundle['protocol'] and p['threshold']==0 and p['case']=='R16'
    source=read(R15/'plans/deployment.json')['spec']
    for k in ('model','model_sha256','stats_sha256','noise_sha256','protocol_sha256','slots_sha256',
              'topology_sha256','N','K','H','E','d','action_blocks','batch','env_seed','noise_seed'):
        assert source[k]==p[k],k
    assert p['harness_commit']=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8'
    return h


@torch.inference_mode()
def main():
    assert __debug__ and ROOT.name=='R16' and Path.cwd()==ROOT
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    d,dev=input_rows()
    pair=projection(dev)
    o,selector,steps=selector_audit(d,pair)
    if sys.argv[1:]==['--selector-only']:return
    best,u,r,gate_steps=gate_audit(d,dev,o,selector,pair)
    report=offline(dev,u,r)
    h=deployment(selector,best,report)
    proof=dict(status='PASS',signature=report['signature'],router_sha256=h,
        train=30598,dev=3372,episodes=[1542,170],task_count=40,leakage=0,unique_oof=len(o['u']),
        selector_steps=steps+selector['step'],gate_steps=gate_steps,best_epoch=best['epoch'],
        dev_error=report['best_error'],selector_pair=pair,reused=report['reused'],missing=report['missing'],
        checks=['accepted_R15_shards','sampling','group_split','paired_projection','fit_moments',
        'every_batch_key','optimizer_state','restart','initial_losses','blind_OOF_replay','missing_join',
        'weighted_gate','each_dev_epoch','earliest_minimum','decompositions','packaged_weights'],
        files={p:digest(p) for p in ['src/audit_train16.py','results/offline.json','results/offline.csv',
             'results/offline_dev.npz','results/offline_masks.csv','plans/deployment.json','weights/router.json']})
    path=Path('checks/audit_train.json')
    if path.exists():assert read(path)==proof
    else:
        tmp=path.with_suffix('.'+str(os.getpid())+'.tmp')
        with tmp.open('xb') as f:
            f.write(encode(proof)+b'\n')
            f.flush()
            os.fsync(f.fileno())
        assert read(tmp)==proof
        os.replace(tmp,path)
        fd=os.open(path.parent,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    print('Independent audit PASS',proof,flush=True)


if __name__=='__main__':main()
