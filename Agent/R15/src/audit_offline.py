"""Independent offline audit. Rebuild errors, train moments and the explicit 21-way decision.
Reads immutable artifacts. Does not invoke any train.py implementation.
"""
import argparse
import hashlib
import json
import math
import os
from itertools import combinations
from pathlib import Path
from uuid import uuid4
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from router import load_router

R=Path(__file__).resolve().parents[1]
PL=R.parent/'R12A/plans'
MASKS=[[]]+[list(c) for c in combinations(range(1,7),3)]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashed(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,
        allow_nan=False,separators=(',',':')).encode()).hexdigest()


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def save_proof(path,proof):
    tmp=path.with_suffix('.'+uuid4().hex+'.tmp')
    with tmp.open('x') as f:
        json.dump(proof,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    assert read(tmp)==proof
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_checkpoints(base,smoke):
    package=base/'weights/router.pt'
    info=read(base/'weights/router.json')
    report=read(base/'results/offline.json')
    status=read(base/'run/train.json')
    restart=read(base/'checks/restart.json')
    ckpt=base/'checkpoints/main'
    assert info['sha256']==report['package_sha256']==digest(package)
    assert restart['status']=='PASS' and restart['step']==6
    assert restart['old_checkpoint_survived_interruption'] and restart['corrupt_fallback_pass']
    assert restart['best_equal'] and len(set(restart['pids']))==3
    assert {'optimizer','model','rng','cursor','perm','history','bad','batch_log'}<=set(restart['fields_equal'])
    assert status['status']=='TRAINED'
    deploy=load(package)
    cfg=deploy['config']
    assert cfg==info['config']==report['config']
    assert cfg['code']==digest(R/'src/train.py') and cfg['router_code']==digest(R/'src/router.py')
    assert cfg['smoke']==smoke and not cfg['binary'] and cfg['seed']==42
    assert cfg['architecture']==[7176,256,128,7] and cfg['batch']==256
    assert cfg['lr']==.0003 and cfg['betas']==[.9,.999] and cfg['decay']==.01 and cfg['clip']==1
    assert cfg['bias_decay']==0 and cfg['patience']==5 and cfg['epochs']==(2 if smoke else 30)
    assert [list(mask) for mask in deploy['paths']]==info['paths']==report['path_order']==MASKS
    assert info['rule']==deploy['rule']
    source=deploy['source']
    assert source==info['source'] and source['sandbox']==smoke
    sig=hashed(dict(config=cfg,source=source,gate=False))
    assert all(x['signature']==sig for x in (report,info,status,deploy,restart))
    history=report['history']
    assert history==status['history'] and len(history)==report['epochs']<=cfg['epochs']
    best=min(history,key=lambda e:e['error'])
    assert best['epoch']==report['best_epoch']==deploy['epoch']==info['best_epoch']==status['best_epoch']
    assert best['step']==deploy['step']==info['step']
    assert best['error']==report['best_error']==status['best_error']
    assert len(history)==cfg['epochs'] or len(history)-best['epoch']==5
    n,nd=(4,4) if smoke else (30598,3372)
    for i,h in enumerate(history,1):
        assert h['epoch']==i and h['step']==math.ceil(n/256)*i
        assert sum(h['counts'])==nd and len(h['counts'])==21 and math.isfinite(h['error'])
        first=min(history[:i],key=lambda e:e['error'])
        assert i-first['epoch']<5 or i==len(history)
    assert status['latest_sha256']==digest(ckpt/'latest.pt')
    assert status['best_sha256']==info['best_sha256']==report['best_sha256']==deploy['best_sha256']==digest(ckpt/'best.pt')
    assert status['reached_step_100']==(status['step']>=100)
    snapshots=['step_000001','best','previous','latest']+(['step_000100'] if status['reached_step_100'] else [])
    for name in snapshots:
        file=ckpt/(name+'.pt')
        h=digest(file)
        rec=read(ckpt/'verified'/(h+'.json'))
        c=load(file)
        assert rec==dict(signature=sig,step=c['step'],sha256=h)
        assert c['config']==cfg and c['signature']==sig and c['source']==source
        assert c['first']==status['first']==read(base/'checks/first.json')
        assert c['first']['delta_norm']>0 and c['first']['grad_norm']>0
        assert len(c['first']['head_row_grad'])==7 and min(c['first']['head_row_grad'])>0
        assert c['first']['optimizer_only_router'] and not c['first']['f5_loaded']
        assert torch.equal(c['mean'],deploy['mean']) and torch.equal(c['std'],deploy['std'])
        assert torch.equal(c['perm'].sort().values,torch.arange(n))
        assert c['cursor']==min(n,(c['step']-(c['epoch']-1)*math.ceil(n/256))*256)
        groups=c['optimizer']['param_groups']
        assert [g['weight_decay'] for g in groups]==[.01,0.]
        assert all(g['lr']==.0003 and tuple(g['betas'])==(.9,.999) for g in groups)
        assert len(c['optimizer']['state'])==6
        assert all(int(v['step'])==c['step'] for v in c['optimizer']['state'].values())
        assert c['history']==history[:len(c['history'])]
        if name=='latest':
            assert c['step']==status['step']==history[-1]['step'] and c['history']==history
            assert c['bad']==len(history)-best['epoch']
        elif name=='best':
            assert c['step']==best['step'] and c['epoch']==best['epoch'] and c['bad']==0
            assert c['model'].keys()==deploy['model'].keys()
            assert all(torch.equal(v,deploy['model'][k]) for k,v in c['model'].items())
        elif name.startswith('step_'):
            assert c['step']==int(name.split('_')[1])
    return deploy,report


def raw_data(smoke,source):
    gate=read(R/'checks/label_gate.json')
    assert gate['status']=='PASS' and gate['signature']==source['manifest'] and gate['F5_frozen']
    files=source['files']
    assert source['files_sha256']==hashed(files)
    if smoke:
        assert files=={f'review/labels/{s}/00000.npz':gate['sandbox'][s]['sha256'] for s in ('train','dev')}
    else:
        manifest=read(R/'checks/labels.json')
        assert manifest['status']=='PASS' and manifest['signature']==source['manifest']
        assert manifest['files']==files
    table=pq.read_table(PL/'windows.parquet',columns=['episode_key','key_sha256','suite','task_id','split'],
                        use_threads=False).to_pydict()
    episode=np.asarray(table['episode_key'])
    tasks=np.asarray([10*['libero_spatial','libero_object','libero_goal','libero_10'].index(s)+k
                      for s,k in zip(table['suite'],table['task_id'])])
    with np.load(PL/'ground_truth.npz') as gt:
        expected=gt['u'].astype(np.float64)
        commands=np.sign(1-2*gt['physical'][:,:,6])
        keys=gt['key']
    assert np.array_equal(keys,np.array(table['key_sha256'],dtype='S64'))
    assert not set(episode[np.array(table['split'])=='train'])&set(episode[np.array(table['split'])=='dev'])
    sets={}
    for split in ('train','dev'):
        idx=np.flatnonzero(np.array(table['split'])==split)
        original=idx[:4] if smoke else idx
        n=len(original)
        m=5 if split=='train' else 21
        data=dict(x=np.empty((n,7176),dtype=np.float32),E6=np.empty((n,m)),Eg=np.empty((n,m)),
                  u=np.empty((n,m),dtype=np.int64),task=tasks[original],ep=episode[original])
        offset=0
        for fn,h in sorted(files.items()):
            if Path(fn).parent.name!=split:
                continue
            assert digest(R/fn)==h
            with np.load(R/fn,allow_pickle=False) as z:
                assert bool(z['smoke'])==smoke and str(z['signature'])==source['manifest']
                count=len(z['key'])
                rows=slice(offset,offset+count)
                i=original[rows]
                assert np.array_equal(keys[i],z['key']) and np.array_equal(z['task'],tasks[i])
                assert np.array_equal(z['row'],i)
                assert np.array_equal(z['batch']*4+z['slot'],np.arange(offset,offset+count))
                u=z['u']
                assert np.all(u[:,:2]==[0,1]) and np.all(np.diff(np.sort(u,axis=1),axis=1)>0)
                assert u.shape==(count,m) and u.max()<=20 and (split=='train' or (u==np.arange(21)).all())
                e6=np.abs(z['normalized'][:,:,:,:6].astype(np.float64)-expected[i,None,:,:6]).sum(axis=(2,3))/48
                eg=np.count_nonzero(np.sign(1-2*z['physical'][:,:,:,6])!=commands[i,None,:],axis=2)/8
                e=e6+eg*.1
                y=(e[:,:1]-e)/(e[:,:1]+e+1e-6)
                for name,val in [('E6',e6),('Eg',eg),('E',e),('y',y)]:
                    assert np.isfinite(val).all() and np.allclose(val,z[name],atol=2e-14,rtol=2e-14),(fn,name)
                data['E6'][rows],data['Eg'][rows],data['u'][rows],data['x'][rows]=z['E6'],z['Eg'],u,z['x']
                offset+=count
        print(split,offset,'verified from raw normalized and gripper actions',flush=True)
        assert offset==n and np.isfinite(data['x']).all()
        data['E']=data['E6']+.1*data['Eg']
        sets[split]=data
    return sets


def moments(train,deploy):
    # Compute in an independent column partition. Only train rows participate.
    for j in range(0,7176,48):
        cols=slice(j,j+48)
        x=train['x'][:,cols].astype(np.float64)
        mean=x.sum(axis=0)/len(x)
        var=((x-mean)**2).sum(axis=0)/len(x)
        std=np.maximum(np.sqrt(var),1.e-6)
        for k,v in [('mean',mean),('std',std)]:
            assert np.array_equal(deploy[k].numpy()[cols],v.astype(np.float32)),(k,j)


@torch.inference_mode()
def decisions(dev,deploy,base):
    model=load_router(base/'weights/router.pt','cpu')
    direct=[]
    scores=[]
    # Independent linear layers and full score table. Stable path order favors empty on ties.
    for a in np.array_split(dev['x'],math.ceil(len(dev['x'])/256)):
        x=torch.from_numpy(a)
        direct.extend(model(x).tolist())
        z=(x-deploy['mean'])/deploy['std']
        state=deploy['model']
        for layer in (0,2,4):
            z=F.linear(z,state[f'{layer}.weight'],state[f'{layer}.bias'])
            if layer!=4:
                z=F.silu(z)
        c=z[:,:6]-z[:,:6].mean(dim=1,keepdim=True)
        all_scores=[torch.zeros(len(x))]
        for i,j,k in MASKS[1:]:
            all_scores.append(z[:,6]+(c[:,i-1]+c[:,j-1]+c[:,k-1]))
        scores.append(torch.stack(all_scores,dim=1))
    table=torch.cat(scores).numpy()
    assert np.isfinite(table).all() and direct==table.argmax(1).tolist()
    assert np.array_equal(table[:,1:].max(1)>0,np.array(direct)>0)
    return np.asarray(direct)


def check_reports(train,dev,selected,report):
    assert selected.tolist()==report['dev_ids']
    fixed=report['fixed']
    estimates=[]
    for k in range(21):
        row,col=np.nonzero(train['u']==k)
        p=1 if k<2 else 3/19
        assert fixed['observations'][k]==len(row) and p==fixed['probabilities'][k]
        estimates.append(float(train['E'][:,0].mean()+
                           np.sum(train['E'][row,col]-train['E'][row,0])/p/len(train['E'])))
    assert np.allclose(estimates,fixed['estimated_E'],atol=1e-12,rtol=1e-12)
    assert np.argmin(estimates[1:])+1==fixed['best_triple'] and np.argmin(estimates)==fixed['best_including_empty']
    idx=np.arange(len(selected))
    const=lambda k:np.full(len(idx),k,dtype=int)
    cases={'P42':const(0),'BS2-42':const(1),'train_best':const(fixed['best_triple']),
           'train_best_including_empty':const(fixed['best_including_empty']),
           'Router':selected,'dev_oracle':dev['E'].argmin(axis=1)}
    for name,path in cases.items():
        r=report['methods'][name]
        assert r['n']==len(idx)
        counts=np.array([(path==k).sum() for k in range(21)])
        assert counts.tolist()==r['counts'] and np.array_equal(counts/len(idx),r['rates'])
        assert r['full_last_fraction']==(path==0).mean()
        for k in ('E','E6','Eg'):
            assert float(dev[k][idx,path].mean())==r[k],(name,k)
        different=0
        switches=0
        pairs=0
        for tid in np.unique(dev['task']):
            where=idx[dev['task']==tid]
            ep=dev['ep'][where]
            u=path[where]
            valid=ep[1:]==ep[:-1]
            count=int(np.count_nonzero(valid&(u[1:]!=u[:-1])))
            tm=r['by_task'][str(tid)]
            assert tm['counts']==np.bincount(u,minlength=21).tolist() and tm['n']==len(u)
            assert tm['switches']==count and tm['adjacent']==int(valid.sum())
            assert tm['distinct']==len(set(u))
            different+=int(len(set(u))>1)
            switches+=count
            pairs+=int(valid.sum())
        assert (different,switches,pairs)==(r['varying_tasks'],r['switches'],r['within_episode_pairs'])
    assert report['methods']['Router']==report['selected']
    assert report['selected']['E']==report['best_error']
    assert report['history'][report['best_epoch']-1]['counts']==report['selected']['counts']
    assert report['beats_best_fixed']==(report['best_error']<min(
        report['methods'][k]['E'] for k in ('P42','BS2-42','train_best')))


def main(smoke):
    assert __debug__ and Path.cwd()==R
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    base=R/'run/smoke' if smoke else R
    deploy,report=verify_checkpoints(base,smoke)
    sets=raw_data(smoke,deploy['source'])
    train,dev=sets['train'],sets['dev']
    moments(train,deploy)
    selected=decisions(dev,deploy,base)
    check_reports(train,dev,selected,report)
    proof=dict(status='PASS',smoke=smoke,signature=deploy['signature'],source=deploy['source']['files_sha256'],
        train=len(train['E']),dev=len(dev['E']),candidates=int(train['E'].size+dev['E'].size),
        earliest_minimum_epoch=deploy['epoch'],mean_dev_E=report['best_error'],
        checks=['raw_actions','train_moments','checkpoint_receipts','epoch_selection','optimizer_steps',
                'deployment','explicit_21_argmax','IPW_fixed','dev_lookup','task_distributions'],
        files={str(p.relative_to(R)):digest(p) for p in [Path(__file__).resolve(),base/'weights/router.pt',
              base/'weights/router.json',base/'results/offline.json',base/'checks/restart.json',
              base/'run/train.json',base/'checkpoints/main/best.pt',base/'checkpoints/main/latest.pt']})
    save_proof(base/'checks/offline_audit.json',proof)
    print('offline audit PASS',proof,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args().smoke)
