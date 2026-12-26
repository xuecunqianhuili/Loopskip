"""R15 single-device training, independent restart audit, selection and offline diagnostics."""
import argparse
import fcntl
import hashlib
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
from router import PATHS, RULE, WIDTH, Decision, candidates, load_router, mlp

ROOT = Path(__file__).resolve().parents[1]
CODE = Path(__file__).resolve()
ROUTER = CODE.with_name('router.py')
SEED = 42
TZ = timezone(timedelta(hours=8))


def now():
    return datetime.now(TZ).isoformat(timespec='seconds')


def canonical(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def syncdir(path):
    fd = os.open(path, os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def dump(path, x, checkpoint=False, previous=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_name('.'+path.name+'.'+uuid4().hex+'.tmp')
    try:
        with temp.open('xb') as f:
            if checkpoint:
                torch.save(x,f)
            else:
                f.write(canonical(x)+b'\n')
            f.flush()
            os.fsync(f.fileno())
        if checkpoint:
            checked = read_pt(temp)
            assert checked['signature']==x['signature'] and checked['step']==x['step']
        else:
            assert canonical(json.loads(temp.read_text()))==canonical(x)
        if checkpoint and path.parent.name in ('main','binary'):
            # Validate against immutable publication receipts. A receipt is durable
            # before the checkpoint rename, so a crash cannot orphan an unsigned latest.
            h=digest(temp)
            dump(path.parent/'verified'/(h+'.json'),dict(signature=x['signature'],step=x['step'],sha256=h))
        if previous and path.exists():
            old = temp.with_suffix('.old')
            os.link(path,old)
            os.replace(old,path.with_name('previous.pt'))
            syncdir(path.parent)
        os.replace(temp,path)
        syncdir(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def read_pt(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def rng_snapshot(generator,device):
    n = np.random.get_state()
    return dict(py=random.getstate(),numpy=(n[0],n[1].tolist(),*n[2:]),
        torch=torch.get_rng_state(),shuffle=generator.get_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)


def restore_rng(state,generator,device):
    random.setstate(state['py'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    generator.set_state(state['shuffle'])
    if device.type=='cuda':
        torch.cuda.set_rng_state(state['cuda'],device)


def verify_data(smoke):
    folder = ROOT/'review'/'labels' if smoke else ROOT/'labels'
    files = {split:sorted((folder/split).glob('*.npz')) for split in ('train','dev')}
    hashes = {str(p.relative_to(ROOT)):digest(p) for paths in files.values() for p in paths}
    assert files['train'] and files['dev']
    gate=json.loads((ROOT/'checks'/'label_gate.json').read_text())
    assert gate['status']=='PASS' and gate['F5_frozen'] and gate['signature']
    if not smoke:
        manifest = json.loads((ROOT/'checks'/'labels.json').read_text())
        assert manifest['status']=='PASS' and manifest['finite']
        assert manifest['duplicate']==manifest['split_overlap']==0
        assert manifest['candidates']=={'train':152990,'dev':70812}
        assert manifest['plan']==digest(ROOT/'plans'/'labels.json')
        assert hashes==manifest['files'], 'shard hash or coverage mismatch'
        assert manifest['signature']==gate['signature']
    else:
        assert hashes=={f'review/labels/{s}/00000.npz':gate['sandbox'][s]['sha256'] for s in files}
    return files,dict(manifest=gate['signature'],sandbox=smoke,
                      files_sha256=sha(canonical(hashes)),files=hashes)


def read_data(smoke):
    files,source = verify_data(smoke)
    sets = {}
    truth = ROOT.parent/'R12A'/'plans'
    with np.load(truth/'batches.npz') as batch, np.load(truth/'ground_truth.npz') as gt:
        expected = {s:gt['key'][batch[s][batch[s]>=0]] for s in files}
    for split, paths in files.items():
        names = ('x','task','key','u','E6','Eg','E','y')
        data = {k:[] for k in names}
        for path in paths:
            with np.load(path, allow_pickle=False) as shard:
                assert bool(shard['smoke'])==smoke and str(shard['signature'])==source['manifest']
                for k in names:
                    data[k].append(shard[k])
        for k in data:
            data[k] = np.concatenate(data[k],axis=0)
        n = len(data['key'])
        assert len(np.unique(data['key']))==n and data['task'].shape==(n,)
        if not smoke:
            assert n=={'train':30598,'dev':3372}[split] and np.array_equal(data['key'],expected[split])
            assert len(np.unique(data['task']))==40
        else:
            assert n>=2 and np.isin(data['key'],expected[split]).all()
        assert data['x'].shape==(n,WIDTH) and data['x'].dtype==np.float32
        for k in names:
            if k!='key':
                assert np.isfinite(data[k]).all(),(split,k)
            if k not in ('x','key','task'):
                assert data[k].shape==(n,5 if split=='train' else 21), (split,k,data[k].shape)
        ids = data['u']
        assert np.issubdtype(ids.dtype,np.integer) and (ids[:,:2]==[0,1]).all()
        assert (ids[:,2:]>=2).all() and (ids<=20).all() and (np.diff(np.sort(ids.astype('int64'),axis=1),axis=1)>0).all()
        if split=='dev':
            assert (ids==np.arange(21)).all()
        e = data['E'].astype('float64')
        assert (data['E6']>=0).all() and ((data['Eg']>=0)&(data['Eg']<=1)).all()
        assert np.allclose(data['E6']+.1*data['Eg'],e,atol=1e-7,rtol=2e-6)
        assert np.all(data['y'][:,0]==0)
        assert np.allclose((e[:,:1]-e)/(e[:,:1]+e+1e-6),data['y'],atol=5e-7,rtol=2e-6)
        data['u']=ids.astype('int64')
        sets[split]=data
        print(now(),split,n,'windows verified',flush=True)
    assert not np.intersect1d(sets['train']['key'],sets['dev']['key']).size
    return sets,source


def fit_stats(x):
    # FP64 accumulation only for train population moments, inference in FP32.
    means,scales=[],[]
    for j in range(0,WIDTH,256):
        b=x[:,j:j+256].astype('float64')
        means.append(b.mean(0))
        scales.append(np.maximum(1e-6,b.std(0,ddof=0)))
    return tuple(torch.from_numpy(np.concatenate(s).astype('float32')) for s in (means,scales))


def setup(device):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    gen=torch.Generator().manual_seed(SEED)
    return gen


def validate_route(decide,raw):
    # 21 explicit scores vs one stable Top-3. Empty is first, so zero always holds.
    ids = torch.arange(1,21,device=raw.device).expand(len(raw),-1)
    all_y = candidates(raw,ids,decide.triples)
    assert torch.isfinite(all_y).all()
    exhaustive = torch.cat((torch.zeros_like(all_y[:,:1]),all_y),dim=1).argmax(1)
    direct = decide(raw)
    assert torch.equal(exhaustive,direct), 'Top3 != explicit 21-way argmax'
    return direct


def tie_tests(device):
    decision=Decision().to(device)
    raw=torch.tensor([[0.]*6+[g] for g in (0.,-1.,1.)]+[
        [3.,3.,3.,3.,0.,0.,-1.], [0.,2.,2.,0.,2.,2.,.1],
        [1.,1.,1.,-1.,-1.,-1.,-3.]],device=device)
    got=validate_route(decision,raw).cpu().tolist()
    assert got==[0,0,1,1,PATHS.index((2,3,5)),0],got
    return got


def config(device,binary,smoke):
    return dict(architecture=[WIDTH,256,128,1 if binary else 7],activation='SiLU',seed=SEED,
        optimizer='AdamW',lr=.0003,betas=[.9,.999],decay=.01,bias_decay=0.,clip=1.,
        batch=256,epochs=2 if smoke else 30,patience=5,smoke=smoke,binary=binary,
        objective='Huber1(123)' if binary else '(Huber1(123)+19/3*sum(Huber1(A)))/20',
        device=str(device),threads=torch.get_num_threads(),torch_version=str(torch.__version__),
        code=digest(CODE),router_code=digest(ROUTER))


class Trainer:
    def __init__(self,data,source,cfg,means,scales,directory,gate=False):
        self.dir=directory
        self.gate=gate
        self.cfg=cfg
        self.source=source
        self.sig=sha(canonical(dict(config=cfg,source=source,gate=gate)))
        self.device=torch.device(cfg['device'])
        self.gen=setup(self.device)
        self.binary=cfg['binary']
        self.net=mlp(self.binary).to(self.device)
        self.route=Decision().to(self.device)
        groups=[dict(params=[p for k,p in self.net.named_parameters() if k.endswith(end)],weight_decay=wd)
                for end,wd in (('weight',cfg['decay']),('bias',0.))]
        assert {id(p) for g in groups for p in g['params']}=={id(p) for p in self.net.parameters()}
        self.opt=torch.optim.AdamW(groups,lr=cfg['lr'],betas=tuple(cfg['betas']),foreach=False)
        self.mean,self.std=means,scales
        self.data=data
        self.n=len(data['train']['key'])
        self.perm=torch.randperm(self.n,generator=self.gen)
        self.cursor=self.step=self.bad=0
        self.epoch=1
        self.history=[]
        self.best_epoch=0
        self.best_error=None
        self.loss=None
        self.batch_log=[]
        self.first=None
        self.ckpt=directory/'checkpoints'/('binary' if self.binary else 'main')
        self.status=directory/'run'/('binary.json' if self.binary else 'train.json')
        self.last=self.ckpt/'latest.pt'
        self.best=self.ckpt/'best.pt'

    def checkpoint(self):
        return dict(signature=self.sig,source=self.source,config=self.cfg,mean=self.mean,std=self.std,
                    model=self.net.state_dict(),optimizer=self.opt.state_dict(),step=self.step,
                    epoch=self.epoch,perm=self.perm,cursor=self.cursor,bad=self.bad,history=self.history,
                    best_epoch=self.best_epoch,best_error=self.best_error,loss=self.loss,
                    rng=rng_snapshot(self.gen,self.device),batch_log=self.batch_log,first=self.first)

    def receipt(self,path):
        if not path.is_file():
            return None
        h=digest(path)
        marker=self.ckpt/'verified'/(h+'.json')
        if not marker.is_file():
            return None
        info=json.loads(marker.read_text())
        assert info['sha256']==h and info['signature']==self.sig, 'checkpoint signature drift'
        return info

    def reload(self,path):
        info=self.receipt(path)
        assert info, ('missing or damaged checkpoint',path)
        ck=read_pt(path)
        assert info['step']==ck['step']
        assert ck['signature']==self.sig and ck['config']==self.cfg and ck['source']==self.source
        assert torch.equal(self.mean,ck['mean']) and torch.equal(self.std,ck['std'])
        self.net.load_state_dict(ck['model'])
        self.opt.load_state_dict(ck['optimizer'])
        for name in ('epoch','step','perm','cursor','bad','history','best_epoch','best_error','loss','batch_log','first'):
            setattr(self,name,ck[name])
        assert torch.equal(self.perm.sort().values,torch.arange(self.n))
        assert 0<=self.cursor<=self.n
        restore_rng(ck['rng'],self.gen,self.device)
        return self

    def recover(self):
        if self.receipt(self.last):
            return self.reload(self.last)
        prev=self.ckpt/'previous.pt'
        if not self.last.exists() and not prev.exists():
            return self
        self.reload(prev)
        archive=None
        if self.last.exists():
            archive=self.ckpt/('damaged-'+uuid4().hex+'.pt')
            os.replace(self.last,archive)
        # Restore a standalone latest so another interruption is independently recoverable.
        dump(self.last,self.checkpoint(),True)
        dump(self.ckpt/('recovery-'+uuid4().hex+'.json'),
             dict(time=now(),previous=digest(prev),step=self.step,damaged=str(archive),signature=self.sig))
        print(now(),'verified fallback to previous',self.step,flush=True)
        return self

    def publish(self,status,**fields):
        if self.gate:
            return
        row=dict(status=status,pid=os.getpid(),device=str(self.device),time=now(),epoch=self.epoch,
                 step=self.step,loss=self.loss,cursor=self.cursor,best_epoch=self.best_epoch,
                 best_error=self.best_error,signature=self.sig,first=self.first,**fields)
        dump(self.status,row)
        print(canonical(row).decode(),flush=True)

    def forward(self,x):
        z=(torch.from_numpy(x).to(self.device)-self.mean.to(self.device))/self.std.to(self.device)
        raw=self.net(z)
        assert torch.isfinite(raw).all()
        return raw

    @torch.no_grad()
    def evaluate(self):
        self.net.eval()
        dev=self.data['dev']
        raw=torch.cat([self.forward(b) for b in np.array_split(dev['x'],max(1,(len(dev['x'])+255)//256))])
        path=(raw[:,0]>0).long() if self.binary else validate_route(self.route,raw)
        path=path.cpu().numpy()
        err=dev['E'][np.arange(len(path)),path].astype('float64').mean()
        return float(err),path,raw.cpu().numpy()

    def finished(self):
        return self.cursor==self.n and (self.bad>=self.cfg['patience'] or self.epoch>=self.cfg['epochs'])

    def update(self):
        if self.cursor==self.n:
            self.epoch+=1
            self.cursor=0
            self.perm=torch.randperm(self.n,generator=self.gen)
        idx=self.perm[self.cursor:self.cursor+self.cfg['batch']].numpy()
        train=self.data['train']
        self.net.train()
        self.opt.zero_grad(set_to_none=True)
        before=[p.detach().clone() for p in self.net.parameters()] if self.step==0 else None
        raw=self.forward(train['x'][idx])
        ids=torch.from_numpy(train['u'][idx,1:]).long().to(self.device)
        y=torch.from_numpy(train['y'][idx,1:]).float().to(self.device)
        if self.binary:
            loss=torch.nn.functional.huber_loss(raw,y[:,:1],delta=1.)
        else:
            pred=candidates(raw,ids,self.route.triples)
            h=torch.nn.functional.huber_loss(pred,y,delta=1.,reduction='none')
            loss=((h[:,0]+(19./3.)*h[:,1:].sum(dim=1))/20.).mean()
        assert torch.isfinite(loss)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.,error_if_nonfinite=True)
        self.opt.step()
        self.loss=float(loss.detach())
        self.step+=1
        self.cursor+=len(idx)
        if self.gate:
            self.batch_log.append(dict(keys=train['key'][idx].astype(str).tolist(),
                                  lr=[g['lr'] for g in self.opt.param_groups],loss=self.loss))
        if self.step==1:
            delta=torch.stack([(p.detach()-a).square().sum() for p,a in zip(self.net.parameters(),before)]).sum().sqrt()
            gradrows=self.net[-1].weight.grad.norm(dim=1)
            assert torch.isfinite(delta) and delta>0 and grad>0 and (gradrows>0).all()
            self.first=dict(loss=self.loss,grad_norm=float(grad),delta_norm=float(delta),
                            head_row_grad=gradrows.tolist(),step=1,optimizer_only_router=True,
                            f5_loaded=False,device=str(self.device))
            if not self.gate:
                self.first.update(pid=os.getpid(),time=now())
                dump(self.dir/'checks'/('first_binary.json' if self.binary else 'first.json'),self.first)
            self.publish('TRAINING')
        if self.cursor==self.n:
            error,path,rawdev=self.evaluate()
            counts=np.bincount(path,minlength=21).tolist()
            gain=rawdev[:,-1].astype(float)
            self.history.append(dict(epoch=self.epoch,step=self.step,error=error,counts=counts,
                                g_mean=float(gain.mean()),g_std=float(gain.std())))
            if self.best_error is None or error<self.best_error:
                self.best_epoch=self.epoch
                self.best_error=error
                self.bad=0
                dump(self.best,self.checkpoint(),True)
            else:
                self.bad+=1
        if self.step in (1,100) or self.cursor==self.n or (self.gate and self.step in (3,6)):
            dump(self.last,self.checkpoint(),True,previous=True)
            if self.step in (1,100):
                self.pin_step()
            self.publish('TRAINING',gradient_norm=float(grad))
        elif self.step%20==0:
            self.publish('TRAINING',gradient_norm=float(grad))

    def pin_step(self):
        # Complete an interrupted hard-link publication during recovery as well.
        snap=self.ckpt/f'step_{self.step:06d}.pt'
        tmp=snap.with_suffix('.'+uuid4().hex+'.tmp')
        os.link(self.last,tmp)
        os.replace(tmp,snap)
        syncdir(self.ckpt)
        assert self.receipt(snap)['step']==self.step



def equal_state(a,b,where='root'):
    assert type(a)==type(b),where
    if torch.is_tensor(a):
        assert a.dtype==b.dtype and torch.equal(a,b),where
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),where
        for k in a: equal_state(a[k],b[k],f'{where}.{k}')
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b),where
        for i,(u,v) in enumerate(zip(a,b)): equal_state(u,v,f'{where}[{i}]')
    else:
        assert a==b,where


def gate_child(parent,kind):
    item=read_pt(parent/'input.pt')
    data={s:{k:(np.asarray(v,dtype='S64') if k=='key' else v.numpy()) for k,v in d.items()}
          for s,d in item['data'].items()}
    work=parent/('continuous' if kind=='full' else 'split')
    t=Trainer(data,item['source'],item['config'],item['mean'],item['std'],work,gate=True)
    if kind=='resume':
        t.reload(t.last)
        assert t.step==3
    while t.step<(3 if kind=='split' else 6):
        t.update()
    if kind=='split':
        # Leave a genuine interrupted temp file next to the previous atomic checkpoint.
        partial=t.last.with_name('.latest.pt.interrupted.tmp')
        with partial.open('wb') as f:
            f.write(t.last.read_bytes()[:4096])
            f.flush()
            os.fsync(f.fileno())
        assert read_pt(t.last)['step']==3 and t.receipt(t.last)['step']==3
        # Separate corruption drill, then leave the real 3+3 branch undisturbed.
        probe=Trainer(data,item['source'],item['config'],item['mean'],item['std'],parent/'corrupt',gate=True)
        dump(probe.ckpt/'previous.pt',read_pt(t.last),True)
        probe.last.write_bytes(partial.read_bytes())
        probe.recover()
        equal_state(probe.checkpoint(),read_pt(t.last))


def gate(directory,t):
    proof=directory/'checks'/'restart.json'
    if proof.exists():
        old=json.loads(proof.read_text())
        if old['signature']==t.sig and old['status']=='PASS':
            return
    parent=directory/'review'/('restart-'+uuid4().hex)
    parent.mkdir(parents=True)
    cut={'train':511,'dev':128}
    data={s:{k:(v[:cut[s]].astype(str).tolist() if k=='key' else torch.from_numpy(v[:cut[s]].copy()))
        for k,v in d.items() if k in ('x','u','y','E','key')} for s,d in t.data.items()}
    cfg=dict(t.cfg,batch=min(256,(len(data['train']['x'])+1)//2))
    item=dict(data=data,mean=t.mean,std=t.std,source=t.source,config=cfg,signature=t.sig,step=0)
    dump(parent/'input.pt',item,True)
    children=[]
    for kind in ('full','split','resume'):
        proc=subprocess.Popen([sys.executable,'-B',str(CODE),'gate-child','--work',str(parent),'--kind',kind],
                              stdin=subprocess.DEVNULL,close_fds=True)
        children.append(proc.pid)
        assert proc.wait()==0,('restart gate',kind)
    path=lambda d: parent/d/'checkpoints'/'main'
    for file in ('latest.pt','best.pt'):
        equal_state(read_pt(path('continuous')/file),read_pt(path('split')/file))
    ck=read_pt(path('split')/'latest.pt')
    assert ck['step']==6 and len(ck['batch_log'])==6 and len(ck['history'])==3
    dump(proof,dict(signature=t.sig,status='PASS',time=now(),device=str(t.device),pids=children,
        samples={s:len(data[s]['x']) for s in data},audit_path=str(parent),step=6,
        old_checkpoint_survived_interruption=True,corrupt_fallback_pass=True,fields_equal=list(ck),best_equal=True,
        gradients=ck['first'],ties=tie_tests(t.device),batch_sha256=sha(canonical(ck['batch_log']))))
    print(now(),'6 vs 3+3 restart PASS',flush=True)


def train(t):
    if not t.binary:
        gate(t.dir,t)
    t.recover()
    if t.step:
        if t.step in (1,100):
            t.pin_step()
        print(now(),'resuming',t.step,flush=True)
    while not t.finished():
        t.update()
    for k in (1,100):
        if t.step>=k:
            assert t.receipt(t.ckpt/f'step_{k:06d}.pt')['step']==k
    t.publish('TRAINED',reached_step_100=t.step>=100,history=t.history,
              latest_sha256=digest(t.last),best_sha256=digest(t.best))


def stats_for(dev,path,episodes):
    row=np.arange(len(path))
    task=dev['task']
    values={k:float(dev[k][row,path].astype('float64').mean()) for k in ('E6','Eg','E')}
    counts=np.bincount(path,minlength=21)
    by_task={}
    changes=(path[1:]!=path[:-1])&(episodes[1:]==episodes[:-1])
    for k in np.unique(task):
        mask=(task==k)
        hist=np.bincount(path[mask],minlength=21)
        by_task[str(k)]=dict(n=int(mask.sum()),counts=hist.tolist(),distinct=int((hist>0).sum()),
            switches=int(changes[mask[1:]].sum()),adjacent=int(((episodes[1:]==episodes[:-1])&mask[1:]).sum()))
    return dict(**values,n=len(row),counts=counts.tolist(),rates=(counts/len(row)).tolist(),
                full_last_fraction=float(counts[0]/len(path)),by_task=by_task,
                varying_tasks=sum(z['distinct']>1 for z in by_task.values()),
                switches=int(changes.sum()),within_episode_pairs=int((episodes[1:]==episodes[:-1]).sum()))


def fixed_estimate(train):
    # Horvitz-Thompson estimate of each difference using the known P42 mean.
    e=train['E'].astype('float64')
    u=train['u']
    sums=np.bincount(u.ravel(),weights=(e-e[:,:1]).ravel(),minlength=21)
    prob=np.array([1,1]+[3/19]*19)
    est=e[:,0].mean()+sums/(len(e)*prob)
    fixed=int(est[1:].argmin()+1)
    return dict(method='mean(E0) + sum(observed(E-E0)/inclusion_probability) / train_windows',
                probabilities=prob.tolist(),observations=np.bincount(u.ravel(),minlength=21).tolist(),
                estimated_E=est.tolist(),best_triple=fixed,best_including_empty=int(est.argmin()))


def select(t):
    status=json.loads(t.status.read_text())
    assert status['status']=='TRAINED' and status['signature']==t.sig
    assert status['best_sha256']==digest(t.best) and status['latest_sha256']==digest(t.last)
    t.reload(t.last)
    assert t.finished()
    history=t.history
    best=min(history,key=lambda k:k['error'])
    assert t.best_epoch==best['epoch']
    t.reload(t.best)
    assert t.epoch==best['epoch'] and t.step==best['step']
    error,path,raw=t.evaluate()
    assert error==best['error']==t.best_error
    dev=t.data['dev']
    # Task and episode ids enter reporting only after the selection is locked.
    import pyarrow.parquet as pq
    keys=pq.read_table(ROOT.parent/'R12A'/'plans'/'windows.parquet',
        columns=['episode_key','key_sha256'],use_threads=False).to_pydict()
    episodes=dict(zip(keys['key_sha256'],keys['episode_key']))
    ep=np.asarray([episodes[k] for k in dev['key'].astype(str)])
    name='binary' if t.binary else 'router'
    summary=dict(signature=t.sig,config=t.cfg,path_order=PATHS,best_epoch=t.best_epoch,
        best_error=t.best_error,history=history,selected=stats_for(dev,path,ep),dev_ids=path.tolist(),dev_only=True,
        source=t.source['files_sha256'],best_sha256=status['best_sha256'],epochs=len(history))
    summary['diagnostics']=dict(
        all_P42=bool((path==0).all()),single_mask=bool(len(np.unique(path))==1),
        g_min=float(raw[:,-1].min()),g_max=float(raw[:,-1].max()),
        g_std=float(raw[:,-1].astype(float).std()),raw_output_std=raw.astype(float).std(0).tolist(),
        selected_masks=np.unique(path).tolist(),all_epochs_P42=all(h['counts'][0]==len(path) for h in history))
    if not t.binary:
        exhaustive=candidates(torch.from_numpy(raw),torch.arange(1,21).expand(len(raw),-1),Decision().triples)
        max_score=exhaustive.max(dim=1).values.double().numpy()
        summary['diagnostics'].update(best_gain_min=float(max_score.min()),best_gain_max=float(max_score.max()),
            best_gain_std=float(max_score.std()),positive=int((max_score>0).sum()),
            zero=int((max_score==0).sum()),negative=int((max_score<0).sum()))
        fixed=fixed_estimate(t.data['train'])
        const=lambda idx:np.full(len(path),idx,dtype='int64')
        cases={'P42':const(0),'BS2-42':const(1),'train_best':const(fixed['best_triple']),
               'train_best_including_empty':const(fixed['best_including_empty']),
               'Router':path,'dev_oracle':dev['E'].argmin(axis=1)}
        values={k:stats_for(dev,v,ep) for k,v in cases.items()}
        summary.update(fixed=fixed,methods=values,beats_best_fixed=error<min(values[k]['E'] for k in
                        ('P42','BS2-42','train_best')),top3_verified=len(dev['x']))
        pack=dict(signature=t.sig,config=t.cfg,step=t.step,epoch=t.epoch,model=t.net.state_dict(),
            mean=t.mean,std=t.std,paths=PATHS,rule=RULE,source=t.source,best_sha256=status['best_sha256'])
        target=t.dir/'weights'/'router.pt'
        info=target.with_suffix('.json')
        if info.exists():
            old=json.loads(info.read_text())
            assert old['signature']==t.sig and old['sha256']==digest(target)
            equal_state(read_pt(target),read_pt_compatible(pack))
        else:
            dump(target,pack,True)
            dump(info,dict(signature=t.sig,sha256=digest(target),router_code=digest(ROUTER),
                config=t.cfg,source=t.source,step=t.step,best_epoch=t.best_epoch,
                best_sha256=status['best_sha256'],mean_sha256=sha(t.mean.numpy().tobytes()),
                std_sha256=sha(t.std.numpy().tobytes()),rule=RULE,paths=PATHS))
        clean=load_router(target,t.device)
        got=torch.cat([clean(torch.from_numpy(x).to(t.device)) for x in
                      np.array_split(dev['x'],max(1,(len(dev['x'])+255)//256))]).cpu().numpy()
        assert np.array_equal(got,path)
        summary.update(package=str(target),package_sha256=digest(target),dev_clean_reload_equal=True)
    output=t.dir/'results'/('binary.json' if t.binary else 'offline.json')
    dump(output,summary)
    print(now(),name,'best_epoch',t.best_epoch,'E',error,'report',output,flush=True)


def read_pt_compatible(obj):
    # Check against a prior CPU-loaded deployment, preserving OrderedDict types.
    if isinstance(obj,dict):
        return type(obj)((k,read_pt_compatible(v)) for k,v in obj.items())
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    return obj


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['train','select','binary','gate-child'])
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--work',type=Path)
    parser.add_argument('--kind',choices=['full','split','resume'])
    args=parser.parse_args()
    if args.stage=='gate-child':
        assert args.work and ROOT in args.work.resolve().parents and args.kind
        gate_child(args.work,args.kind)
        return
    device=torch.device(args.device)
    if device.type=='cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    binary=args.stage=='binary'
    directory=(ROOT/'run'/'smoke') if args.smoke else ROOT
    (directory/'run').mkdir(parents=True,exist_ok=True)
    lock=(directory/'run'/('binary.lock' if binary else 'trainer.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    setup(device)
    cfg=config(device,binary,args.smoke)
    data,source=read_data(args.smoke)
    mean,std=fit_stats(data['train']['x'])
    t=Trainer(data,source,cfg,mean,std,directory)
    if args.stage in ('train','binary'):
        train(t)
    if args.stage in ('select','binary'):
        select(t)


if __name__=='__main__':
    main()
