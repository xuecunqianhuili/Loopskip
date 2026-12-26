"""Deterministic R16 cross-fitting and checkpoint trainer. Run under R16/env.sh."""
import fcntl
import io
import json
import math
import os
from pathlib import Path
import sys
import subprocess
from uuid import uuid4
import numpy as np
import torch
from torch.nn import functional as F
import model16 as M
# Pure R15 serialization, CPU RNG and train-only moments, invoked with R16 paths.
from train import (canonical, sha, digest, now, syncdir, dump, read_pt, rng_snapshot,
                   restore_rng, setup, equal_state, fit_stats)

ROOT=Path(__file__).resolve().parents[1]
CPU=torch.device('cpu')
CODE=Path(__file__).resolve()


def read(p):
    return json.loads(Path(p).read_bytes())


def filehash(p):
    with Path(p).open('rb') as f:
        from hashlib import sha256
        h=sha256()
        for block in iter(lambda:f.read(8388608),b''):
            h.update(block)
    return h.hexdigest()


def atomic(path,data,immutable=True):
    p=Path(path)
    if immutable and p.exists():
        assert p.read_bytes()==data,('locked file differs',str(p))
        return
    t=p.with_name('.'+p.name+uuid4().hex)
    with t.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    assert digest(t)==sha(data)
    os.replace(t,p)
    syncdir(p.parent)


def lockjson(path,obj):
    atomic(path,canonical(obj)+b'\n')


def locknpz(path,**arr):
    b=io.BytesIO()
    np.savez(b,**arr)
    with np.load(io.BytesIO(b.getvalue())) as z:
        assert set(arr)==set(z.files) and all(np.array_equal(z[k],v) for k,v in arr.items())
    atomic(path,b.getvalue())


def hardlink(src,dest):
    if dest.exists() and os.path.samefile(src,dest):
        return
    t=dest.with_name('.'+dest.name+uuid4().hex)
    os.link(src,t)
    os.replace(t,dest)
    syncdir(dest.parent)


def data(split):
    p='cache/'+split+'.npz'
    info=read('checks/audit.json')
    assert info['status']=='PASS' and filehash(p)==info['files'][p]
    with np.load(p) as z:
        d={k:z[k] for k in z.files}
    assert d['x'].shape==({'train':30598,'dev':3372}[split],7176)
    assert np.isfinite(d['x']).all() and d['x'].dtype==np.float32
    return d


def foldplan(d):
    rng=np.random.default_rng(42)
    groups={}
    for t in range(40):
        episodes=np.unique(d['ep'][d['task']==t].astype(str))
        assert len(episodes)>2
        for j,k in enumerate(rng.permutation(episodes)):
            assert str(k) not in groups
            groups[str(k)]=dict(task=t,fold=j%3)
    assert len(groups)==1542
    folds=np.array([groups[k]['fold'] for k in d['ep'].astype(str)],dtype=np.int64)
    rows=[[k,e,int(f)] for k,e,f in zip(d['key'].astype(str).tolist(),d['ep'].astype(str).tolist(),folds)]
    manifest=dict(seed=42,algorithm='task ascending, shuffled sorted episodes, round robin modulo 3',
                  episodes=groups,windows=rows,sha256=sha(canonical(rows)))
    lockjson('plans/folds.json',manifest)
    return folds


def configuration(tag,keys,extra):
    pair=read('plans/selector_choice.json')['pair']
    assert type(pair)==bool
    head='gate' if tag=='gate' else 'selector'
    return dict(tag=tag,head=head,pair=pair,seed=42,batch=256,optimizer='AdamW',lr=.0003,
        betas=[.9,.999],eps=1e-8,weight_decay=.01,bias_decay=0.,grad_clip=1.,dtype='float32',
        epochs=30 if head=='gate' else 4,patience=5 if head=='gate' else None,
        architecture=[7184,64,1] if head=='gate' else [7176,256,128,22 if pair else 7],
        loss='w/mean(w) * squared error' if head=='gate' else '(Huber(123)+19/3*sum(Huber(A)))/20',
        threads=4,device='cpu',pytorch=str(torch.__version__),n=len(keys),
        keys=sha(keys.astype('S64').tobytes()),source=read('checks/audit.json')['files']['cache/train.npz'],
        folds=filehash('plans/folds.json'),choice=filehash('plans/selector_choice.json'),
        code=digest(CODE),model_code=filehash('src/model16.py'),
        helper=filehash('../R15/src/train.py'),extra=extra)


def selector_loss(a,ids,y):
    pred=a.gather(1,ids-1)
    h=F.huber_loss(pred,y,delta=1.,reduction='none')
    return ((h[:,0]+(19./3.)*h[:,1:].sum(1))/20.).mean()


def tensor64(x):
    return torch.from_numpy(np.asarray(x,dtype=np.int64))


def selector_data(d,fit):
    keys=d['key'][fit].astype(str).tolist()
    x=d['x'][fit]
    mean,std=fit_stats(x)
    stats=dict(mean=mean,std=std)
    return dict(keys=keys,x=(torch.from_numpy(x)-mean)/std,
        ids=tensor64(d['u'][fit,1:]),y=torch.tensor(d['y'][fit,1:],dtype=torch.float32)),stats


@torch.inference_mode()
def predict(net,stats,x):
    X,P=M.tables()
    a=torch.cat([M.scores(net((torch.from_numpy(chunk)-stats['mean'])/stats['std']),X,P)
                 for chunk in np.array_split(x,math.ceil(len(x)/256))])
    u,score,gap=M.propose(a)
    return tuple(t.numpy() for t in (u,score,gap))


class Fit:
    def __init__(self,cfg,d,stats,work=None):
        self.cfg,self.d,self.stats=cfg,d,stats
        self.sig=sha(canonical(cfg))
        self.tag=cfg['tag']
        self.sandbox=work is not None
        self.path=work if self.sandbox else ROOT/'checkpoints'/self.tag
        self.path.mkdir(exist_ok=True,parents=True)
        self.markers=self.path/'verified'
        self.markers.mkdir(exist_ok=True)
        lockjson(self.path/'config.json',dict(signature=self.sig,config=cfg,sandbox=self.sandbox))
        self.gen=setup(CPU)
        self.gate=cfg['head']=='gate'
        self.net=M.gate() if self.gate else M.selector(cfg['pair'])
        self.X,self.P=M.tables()
        groups=[dict(params=[p for k,p in self.net.named_parameters() if k.endswith(n)],weight_decay=w)
                for n,w in [('weight',.01),('bias',0.)]]
        self.opt=torch.optim.AdamW(groups,lr=3e-4,betas=(.9,.999),eps=1e-8,foreach=False)
        self.n=len(d['keys'])
        self.s=dict(step=0,epoch=1,cursor=0,perm=torch.randperm(self.n,generator=self.gen),
            bad=0,best_error=None,best_epoch=0,history=[],batch_log=[],loss=None,first=None)
        self.latest=self.path/'latest.pt'
        self.prev=self.path/'previous.pt'

    def snapshot(self):
        return dict(**self.s,signature=self.sig,sandbox=self.sandbox,config=self.cfg,stats=self.stats,
            model=self.net.state_dict(),optimizer=self.opt.state_dict(),rng=rng_snapshot(self.gen,CPU))

    def receipt(self,p):
        if not p.exists():return False
        h=filehash(p)
        path=self.markers/(h+'.json')
        if not path.exists():return False
        meta=read(path)
        assert meta['sha256']==h and meta['signature']==self.sig and meta['sandbox']==self.sandbox
        return True

    def link_epoch(self):
        s=self.s
        if s['cursor']==self.n:
            hardlink(self.latest,self.path/('epoch_%02d.pt'%s['epoch']))
            if self.gate and s['best_epoch']==s['epoch']:
                hardlink(self.latest,self.path/'best.pt')
        if s['step'] in (1,100):
            hardlink(self.latest,self.path/('step_%06d.pt'%s['step']))

    def save(self):
        p=self.path/('.pending-'+uuid4().hex+'.pt')
        dump(p,self.snapshot(),True)
        h=filehash(p)
        lockjson(self.markers/(h+'.json'),dict(sha256=h,step=self.s['step'],signature=self.sig,sandbox=self.sandbox))
        if self.latest.exists():
            assert self.receipt(self.latest)
            hardlink(self.latest,self.prev)
        os.replace(p,self.latest)
        syncdir(self.path)
        self.link_epoch()

    def resume(self):
        if not self.latest.exists() and not self.prev.exists():
            return
        if not self.receipt(self.latest):
            assert self.receipt(self.prev),'no intact prior checkpoint'
            if self.latest.exists():
                os.replace(self.latest,self.path/('damaged-'+uuid4().hex+'.pt'))
            hardlink(self.prev,self.latest)
        ck=read_pt(self.latest)
        assert ck['signature']==self.sig and ck['config']==self.cfg and ck['sandbox']==self.sandbox
        equal_state(self.stats,ck['stats'])
        self.net.load_state_dict(ck['model'])
        self.opt.load_state_dict(ck['optimizer'])
        for k in self.s:self.s[k]=ck[k]
        assert torch.equal(self.s['perm'].sort().values,torch.arange(self.n))
        restore_rng(ck['rng'],self.gen,CPU)
        self.link_epoch()

    def progress(self,completed=False):
        if self.sandbox:return
        s={k:v for k,v in self.s.items() if k not in ('perm','batch_log','history')}
        item=dict(**s,pid=os.getpid(),device='cpu',time=now(),tag=self.tag,signature=self.sig,
                  status='TRAINED' if completed else 'TRAINING',n=self.n)
        dump(ROOT/'run'/(self.tag+'.json'),item)
        print(now(),self.tag,'epoch',s['epoch'],'step',s['step'],'loss',s['loss'],'best',s['best_epoch'],s['best_error'],flush=True)

    @torch.no_grad()
    def validate(self):
        v=self.d['dev']
        gate=torch.cat([self.net(q)[:,0] for q in v['x'].split(256)])
        route=M.decide(v['u'],gate).numpy()
        e=float(v['E'][np.arange(len(route)),route].mean())
        return dict(error=e,counts=np.bincount(route,minlength=21).tolist(),min=float(gate.min()),max=float(gate.max()))

    def update(self):
        d,s=self.d,self.s
        if s['cursor']==self.n:
            s.update(epoch=s['epoch']+1,perm=torch.randperm(self.n,generator=self.gen),cursor=0)
        i=s['perm'][s['cursor']:s['cursor']+256]
        self.opt.zero_grad(set_to_none=True)
        before=[p.detach().clone() for p in self.net.parameters()] if not s['step'] else None
        raw=self.net(d['x'][i])
        assert torch.isfinite(raw).all()
        if self.gate:
            loss=((raw[:,0]-d['y'][i]).square()*d['weight'][i]).mean()
        else:
            loss=selector_loss(M.scores(raw,self.X,self.P),d['ids'][i],d['y'][i])
        assert torch.isfinite(loss)
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.,error_if_nonfinite=True)
        self.opt.step()
        s.update(loss=float(loss.detach()),step=s['step']+1,cursor=s['cursor']+len(i))
        s['batch_log'].append(dict(keys=sha(canonical([d['keys'][j] for j in i.tolist()])),
            lr=[group['lr'] for group in self.opt.param_groups],loss=s['loss']))
        if before is not None:
            change=sum((a-p.detach()).square().sum() for a,p in zip(before,self.net.parameters())).sqrt()
            row=self.net[-1].weight.grad.norm(dim=1)
            assert torch.isfinite(change) and change>0 and g>0 and (row>0).all()
            s['first']=dict(grad_norm=float(g),delta_norm=float(change),output_grad=row.tolist(),
                loss=s['loss'],step=1,device='cpu',F5_loaded=False)
            if not self.sandbox:
                s['first'].update(pid=os.getpid(),time=now())
        if s['cursor']==self.n:
            entry=dict(epoch=s['epoch'],step=s['step'],loss=s['loss'])
            if self.gate:
                entry.update(self.validate())
                if s['best_error'] is None or entry['error']<s['best_error']:
                    s.update(best_epoch=s['epoch'],best_error=entry['error'],bad=0)
                else:s['bad']+=1
            s['history'].append(entry)
        if s['step'] in (1,100) or s['cursor']==self.n or (self.sandbox and s['step'] in (3,6)):
            self.save()
            self.progress()
        elif s['step']%40==0:self.progress()

    def train(self):
        self.resume()
        while self.s['cursor']!=self.n or (self.s['epoch']<self.cfg['epochs'] and self.s['bad']<5):
            self.update()
        self.progress(True)
        assert self.receipt(self.latest)
        return self


def sandbox_child(work,mode):
    assert ROOT/'review' in work.resolve().parents
    p=read_pt(work/'input.pt')
    trainer=Fit(p['cfg'],p['data'],p['stats'],work/('full' if mode=='full' else 'split'))
    if mode=='resume':
        trainer.resume()
        assert trainer.s['step']==3
    while trainer.s['step']<(3 if mode=='first' else 6):
        trainer.update()
    if mode=='first':
        # Simulate death before the atomic replace, then let an independent process recover.
        with (trainer.path/'.interrupted.tmp').open('xb') as f:
            f.write(trainer.latest.read_bytes()[:4096])
            f.flush()
            os.fsync(f.fileno())
        assert trainer.receipt(trainer.latest) and read_pt(trainer.latest)['step']==3


def sandbox(cfg,d,stats):
    proof=ROOT/'checks'/('restart_'+cfg['head']+'.json')
    if proof.exists():
        p=read(proof)
        assert p['signature']==sha(canonical(cfg)) and p['status']=='PASS'
        return
    work=ROOT/'review'/('restart_'+cfg['head']+'_'+uuid4().hex)
    work.mkdir()
    sample={k:v[:511].clone() if torch.is_tensor(v) else v[:511] for k,v in d.items() if k!='dev'}
    if 'dev' in d:
        sample['dev']=dict(x=d['dev']['x'][:100].clone(),u=d['dev']['u'][:100].clone(),
                           E=torch.from_numpy(d['dev']['E'][:100].copy()))
    dump(work/'input.pt',dict(signature=sha(canonical(cfg)),step=0,cfg=cfg,data=sample,stats=stats),True)
    pids=[]
    for mode in ('full','first','resume'):
        p=subprocess.Popen([sys.executable,'-B',str(CODE),'sandbox',str(work),mode],
            stdin=subprocess.DEVNULL,close_fds=True)
        pids.append(p.pid)
        assert p.wait()==0,mode
    for item in ['latest.pt','previous.pt']+(['best.pt'] if 'dev' in d else []):
        equal_state(read_pt(work/'full'/item),read_pt(work/'split'/item))
    ck=read_pt(work/'full/latest.pt')
    assert ck['step']==6 and len(ck['batch_log'])==6 and len(ck['history'])==3
    dump(proof,dict(signature=ck['signature'],status='PASS',device='cpu',fields=list(ck),
        interrupted_temp_ignored=True,pids=pids,gradient=ck['first'],path=str(work),steps=6,
        keys_sha256=sha(canonical(ck['batch_log']))))
    print(now(),cfg['head'],'6 vs 3+3 exact resume PASS',flush=True)


def selector_checks(d):
    setup(CPU)
    X,P=M.tables()
    a=torch.randn(120,22)
    c=a[:,:6]-a[:,:6].mean(1,keepdim=True)
    for size in (7,22):
        s=M.scores(a[:,:size],X,P)
        explicit=[]
        for j,u in enumerate(M.PATHS[1:]):
            val=a[:,6]+sum(c[:,b-1] for b in u)
            if size==22:
                val=val+sum(P[j,k]*a[:,7+k] for k in range(15))
            explicit.append(val)
        slow=torch.stack(explicit,1)
        assert torch.allclose(s,slow,atol=2e-6,rtol=2e-6)
        uid,best,gap=M.propose(s)
        assert torch.equal(uid,1+slow.argmax(1)) and (gap>=0).all()
    uid,score,gap=M.propose(torch.tensor([[-1.]*20,[.0]*20,[9.]+[1.]*19]))
    assert uid.tolist()==[1]*3 and gap.tolist()==[0,0,8]
    assert M.decide(uid,torch.tensor([0.,1.,-1.])).tolist()==[0,1,0]
    y=torch.tensor(d['y'][:120,1:],dtype=torch.float32)
    ids=tensor64(d['u'][:120,1:])
    assert (ids[:,0]==1).all() and (ids[:,1:]>1).all() and y.min()<0<y.max()
    delta=d['E'][:,:1]-d['E']
    assert np.array_equal(np.sign(delta),np.sign(d['y']))
    diff=(s.double().gather(1,ids-1)-y.double()).abs()
    h=torch.where(diff<1,diff.square()*.5,diff-.5)
    expected=(h*torch.tensor([1,19/3,19/3,19/3],dtype=torch.float64)).sum(1).mean()/20
    assert abs(float(selector_loss(s,ids,y))-float(expected))<1e-6
    return dict(max_abs=float((slow-s).abs().max()),projection=float(torch.max(torch.abs(
        torch.cat((torch.ones(20,1),X),1).T@P))),tie_ids=uid.tolist(),explicit_labels=len(y))


def train_selector(d,index,tag):
    sample,stats=selector_data(d,index)
    cfg=configuration(tag,d['key'][index],{})
    if tag=='fold0':
        sandbox(cfg,sample,stats)
    t=Fit(cfg,sample,stats).train()
    assert t.s['epoch']==4 and t.s['cursor']==len(index)
    print(now(),tag,t.sig,'trained',len(index),'windows',flush=True)
    return t


def propose_stage():
    d=data('train')
    tests=selector_checks(d)
    folds=foldplan(d)
    n=len(folds)
    oof=dict(key=d['key'],ep=d['ep'],fold=folds,u=np.zeros(n,dtype=np.int64),
        score=np.full(n,np.nan,dtype=np.float32),gap=np.full(n,np.nan,dtype=np.float32),
        model=np.zeros(n,dtype='S64'))
    models={}
    for f in range(3):
        fit=np.flatnonzero(folds!=f)
        held=np.flatnonzero(folds==f)
        assert not set(d['ep'][fit])&set(d['ep'][held])
        t=train_selector(d,fit,'fold'+str(f))
        h=filehash(t.latest)
        models[str(f)]=dict(signature=t.sig,sha256=h,fit=len(fit),held=len(held),step=t.s['step'])
        # The prediction routine has no access to candidate ids or targets.
        u,score,gap=predict(t.net,t.stats,d['x'][held])
        oof['u'][held],oof['score'][held],oof['gap'][held],oof['model'][held]=u,score,gap,h
        del t
    assert np.all((oof['u']>0)&(oof['u']<=20)) and np.isfinite(oof['score']).all()
    assert np.isfinite(oof['gap']).all() and np.all(oof['gap']>=0)
    locknpz('plans/oof.npz',**oof)
    freeze=dict(models=models,sha256=filehash('plans/oof.npz'),folds=filehash('plans/folds.json'),
                n=n,status='PASS',choice=filehash('plans/selector_choice.json'))
    freeze['signature']=sha(canonical(freeze))
    lockjson('plans/oof.json',freeze)
    print(now(),'OOF frozen before join',freeze,flush=True)
    with np.load('plans/oof.npz') as z:
        u=z['u']
    missing=np.flatnonzero(~(u[:,None]==d['u']).any(axis=1))
    rows=[dict(index=int(i),key=d['key'][i].decode(),u=int(u[i]),
               **{k:int(d[k][i]) for k in ('row','batch','slot')}) for i in missing]
    assert len(set(r['key'] for r in rows))==len(rows)<=n
    atomic('plans/missing_pairs.jsonl',b''.join(canonical(r)+b'\n' for r in rows))
    done=dict(**freeze,tests=tests,missing=len(rows),reused=n-len(rows),
        missing_sha256=filehash('plans/missing_pairs.jsonl'),counts=np.bincount(u,minlength=21).tolist())
    lockjson('checks/propose.json',done)
    print(now(),'PROPOSE_OOF',done,flush=True)


def verified_oof(d):
    rec=read('checks/propose.json')
    assert rec['status']=='PASS' and rec['sha256']==filehash('plans/oof.npz')
    assert rec['folds']==filehash('plans/folds.json') and rec['choice']==filehash('plans/selector_choice.json')
    assert rec['missing_sha256']==filehash('plans/missing_pairs.jsonl')
    with np.load('plans/oof.npz') as z:
        assert np.array_equal(d['key'],z['key'])
        return dict(z)


def final_stage():
    d=data('train')
    verified_oof(d)
    t=train_selector(d,np.arange(len(d['key'])),'final')
    p=t.path/'final.pt'
    hardlink(t.latest,p)
    lockjson('checks/final.json',dict(signature=t.sig,status='PASS',sha256=filehash(p),step=t.s['step'],
             n=t.n,epoch=t.s['epoch'],path=str(p.relative_to(ROOT))))


def main():
    assert __debug__ and Path.cwd()==ROOT and ROOT.name=='R16'
    setup(CPU)
    cmd=sys.argv[1]
    if cmd=='sandbox':
        sandbox_child(Path(sys.argv[2]),sys.argv[3])
        return
    assert cmd in ('propose','final','gate','freeze')
    with (ROOT/'run'/('training_'+cmd+'.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if cmd=='propose':propose_stage()
        elif cmd=='final':final_stage()
        else:
            import gate16
            (gate16.gate_stage if cmd=='gate' else gate16.freeze_stage)()


if __name__=='__main__':
    main()
