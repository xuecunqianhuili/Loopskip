"""Read-only R20 replay independent of router_fit. Run under R20/env.sh, on CPU only.

Use --demo-only after the initial Gate, or no arguments after calibration. --fixture
is restricted to synthetic selftest directories and always reports test=true.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import argparse,hashlib,json,math,sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
E='1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932'
U=list(combinations(range(6),3))
J=list(combinations(range(6),2))
X=torch.tensor([[float(j in u) for j in range(6)] for u in U],dtype=torch.float32)
# On uniform three-of-six masks the residualized pair is I_ij - (I_i+I_j)/2 + .3.
# This closed form avoids the production pseudoinverse and its rank-deficient design.
P=torch.tensor([[float(i in u and j in u)-.5*((i in u)+(j in u))+.3 for i,j in J]
                for u in U],dtype=torch.float32)

def content(obj):
    b=json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode()
    return hashlib.sha256(b).hexdigest()

def read(f):
    return json.loads(Path(f).read_bytes())

@lru_cache(None)
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):
            h.update(block)
    return h.hexdigest()

def checked(path):
    r=read(path)
    assert r['status']=='PASS' and r['signature']==content({k:v for k,v in r.items() if k!='signature'})
    for name,digest in r['files'].items():
        assert sha(name)==digest,name
    return r

def arrays(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def pt(f):
    return torch.load(f,map_location='cpu',weights_only=True)

def eq(a,b,name):
    a,b=np.asarray(a),np.asarray(b)
    assert a.shape==b.shape and np.array_equal(a,b),name

def byte_eq(a,b,name):
    a,b=np.asarray(a),np.asarray(b)
    assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),name

def nearby(a,b,name):
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=2e-12,err_msg=name)

def layer(p,i,t):
    return F.linear(t,p[str(i)+'.weight'],p[str(i)+'.bias'])

def selector(p,stats,x):
    raw=[]
    # Keep the Linear and projection matrix products on exactly one observation.
    for row in torch.from_numpy(x).split(1):
        z=(row-stats['mean'])/stats['std']
        r=layer(p,4,F.silu(layer(p,2,F.silu(layer(p,0,z)))))
        main=r[:,:6]
        a=r[:,6:7]+(main-main.mean(1,keepdim=True))@X.T+r[:,7:]@P.T
        raw.append(a)
    a=torch.cat(raw)
    assert a.shape==(len(x),20) and torch.isfinite(a).all()
    best,idx=torch.sort(a,dim=1,descending=True,stable=True)
    return dict(scores=a.numpy(),u=(idx[:,0]+1).numpy(),score=best[:,0].numpy(),
                gap=(best[:,0]-best[:,1]).numpy())

def gate_x(bundle,raw,proposal):
    z=(torch.from_numpy(raw)-bundle['mean'])/bundle['std']
    code=X[proposal['u']-1]
    values=torch.from_numpy(np.stack([proposal['score'],proposal['gap']],axis=1))
    return torch.cat((z,code,(values-bundle['mu'])/bundle['sd']),1)

def gate_eval(p,x):
    h=torch.cat([F.silu(layer(p,0,row)) for row in x.split(1)])
    value=torch.cat([layer(p,2,row) for row in h.split(1)])[:,0]
    assert torch.isfinite(h).all() and torch.isfinite(value).all()
    return h.numpy(),value.numpy()

def check_moments(x,stats):
    # Accumulate in slices of 128 columns, independently of the trainer.
    for j in range(0,x.shape[1],128):
        sl=slice(j,j+128)
        a=x[:,sl].astype(np.float64)
        mu=a.mean(0)
        sigma=np.sqrt(np.mean((a-mu)**2,axis=0)).clip(1e-6)
        byte_eq(mu.astype('float32'),stats['mean'][sl],'training mean')
        byte_eq(sigma.astype('float32'),stats['std'][sl],'training std')

def checkpoint(tag,keys):
    path=Path('checkpoints')/tag
    ck=pt(path/'latest.pt')
    cfg=ck['config']
    assert content(cfg)==ck['signature']==read(path/'config.json')['signature']
    assert cfg['tag']==tag and cfg['pair'] and cfg['seed']==42 and cfg['n']==len(keys)
    assert ck['cursor']==len(keys) and cfg['order']==content(keys.tolist())
    assert ck['step']==len(ck['batch_log'])==math.ceil(len(keys)/256)*ck['epoch']
    assert (ck['epoch']<=30 if tag=='gate' else ck['epoch']==4) and ck['first']['delta_norm']>0
    assert len(ck['history'])==ck['epoch']
    assert all(v['step'].item()==ck['step'] for v in ck['optimizer']['state'].values())
    g=torch.Generator().manual_seed(42)
    step=0
    for _ in range(ck['epoch']):
        perm=torch.randperm(len(keys),generator=g)
        for subset in perm.split(256):
            batch=ck['batch_log'][step]
            assert batch['keys']==content(keys[subset.numpy()].tolist()),(tag,step)
            assert batch['lr']==[.0003,.0003] and math.isfinite(batch['loss'])
            step+=1
    eq(perm,ck['perm'],tag+' final permutation')
    for i,group in enumerate(ck['optimizer']['param_groups']):
        assert group['weight_decay']==(.01,0.)[i] and tuple(group['betas'])==(.9,.999)
        assert group['eps']==1e-8 and group['lr']==.0003
    return ck

def package(stem,test):
    path='weights/'+stem
    b=pt(path+'.pt')
    info=read(path+'.json')
    spec=read('plans/'+('initial' if stem=='initial' else 'deployment')+'.json')
    assert spec['router_sha256']==sha(path+'.pt')==info['sha256']
    assert b['signature']==info['signature']==spec['signature']
    assert spec['signature']==content({k:v for k,v in spec.items() if k not in ('router_sha256','signature')})
    assert info['test']==spec['test']==test and info['threshold']==0 and info['E_sha256']==E
    assert info['protocol_sha256']==sha('plans/protocol.json')
    assert spec['protocol']==read('plans/protocol.json') and spec['protocol']['weight']['checkpoint_sha256']==E
    assert b['paths']==[()]+[tuple(j+1 for j in u) for u in U]
    assert b['pairs']==[tuple(j+1 for j in p) for p in J] and b['pair'] is True
    for f,h in spec['source'].items():
        path=ROOT/f if f.startswith(('../','src/')) else f
        assert sha(path)==h,f
    byte_eq(X,b['X'],'six-bit table')
    byte_eq(P,b['P'],'orthogonal pair projection')
    for k in ('X','P','mean','std','mu','sd'):
        assert b[k].dtype==torch.float32 and torch.isfinite(b[k]).all()
        assert hashlib.sha256(b[k].numpy().tobytes()).hexdigest()==spec['arrays'][k]['sha256']
    return b,spec

def check_demo(test):
    freeze=checked('plans/oof.json')
    prop=checked('checks/propose.json')
    final=checked('checks/final.json')
    gate=checked('checks/gate.json')
    bundle,spec=package('initial',test)
    train=arrays('labels/train.npz')
    dev=arrays('labels/dev.npz')
    o=arrays('plans/oof.npz')
    fill=arrays('labels/fill.npz')
    labels=arrays('results/gate_labels.npz')
    keys=train['key'].astype(str)
    assignments=read('plans/folds.json')['windows']
    assert assignments==[[k,int(t),int(e),int(f)] for k,t,e,f in zip(keys,train['task'],train['ep'],train['fold'])]
    manifest={str(r['id']):r for r in map(json.loads,Path('plans/demo.jsonl').read_bytes().splitlines())}
    identity={}
    observed=set()
    for split,d,width in [('train',train,5),('dev',dev,21)]:
        assert d['u'].shape==d['E'].shape==(len(d['x']),width)
        assert d['x'].dtype==np.float32 and d['x'].shape[1]==7197
        assert np.isfinite(d['x']).all() and np.isfinite(d['E']).all() and (d['E']>=0).all()
        for i,k in enumerate(d['key'].astype(str)):
            assert k not in observed
            observed.add(k)
            row=manifest[k]
            ep=(int(d['task'][i]),int(d['ep'][i]))
            fold=int(d['fold'][i]) if split=='train' else -1
            assert identity.setdefault(ep,(split,fold))==(split,fold)
            assert (row['task'],row['episode'])==ep and (row['split'],row['fold'])==(split,fold)
            assert row['paths']==d['u'][i].tolist() and len(set(row['paths']))==width
            assert row['paths'][:2]==[0,1] and set(row['paths']).issubset(range(21))
            if split=='dev':
                assert row['paths']==list(range(21))
    assert observed==set(manifest)
    if not test:
        assert len(identity)==24000 and len(keys)==30600 and len(dev['x'])==3360
    for key in ('key','ep','fold'):
        eq(o[key],train[key],key)
    updates={}
    for f in range(3):
        hold=o['fold']==f
        assert hold.any() and not set(zip(o['ep'][hold],train['task'][hold]))&set(zip(o['ep'][~hold],train['task'][~hold]))
        tag='fold'+str(f)
        ck=checkpoint(tag,keys[~hold])
        check_moments(train['x'][~hold],ck['stats'])
        replay=selector(ck['model'],ck['stats'],train['x'][hold])
        for k in ('u','score','gap'):
            byte_eq(replay[k],o[k][hold],tag+' OOF '+k)
        h=sha('checkpoints/'+tag+'/latest.pt')
        assert set(o['model'][hold].astype(str))=={h} and freeze['models'][f]['latest_sha256']==h
        updates[tag]=ck['step']
        print('verified',tag,int(hold.sum()),'held-out windows',file=sys.stderr,flush=True)
    assert sum(updates.values())==prop['steps']
    known=train['u']==o['u'][:,None]
    assert np.all(known.sum(1)<=1)
    missing=np.flatnonzero(~known.any(1))
    requested=list(map(json.loads,Path('plans/missing_pairs.jsonl').read_bytes().splitlines()))
    assert requested==[dict(index=int(i),key=keys[i],u=int(o['u'][i])) for i in missing]
    assert len(missing)==prop['missing']==len(fill['key'])
    extra=dict(zip(fill['key'].astype(str),zip(fill['u'],fill['E'])))
    e=(known*train['E'].astype(np.float64)).sum(1)
    for i in missing:
        u,e[i]=extra[keys[i]]
        assert u==o['u'][i]
    e0=train['E'][:,0].astype(np.float64)
    mass=e0+e+1e-6
    for k,v in dict(E0=e0,E=e,u=o['u'],key=keys,reused=known.any(1),y=(e0-e)/mass,weight=mass/mass.mean()).items():
        eq(labels[k],v,'gate join '+k)
    assert gate['mean_weight']==mass.mean()
    ck=checkpoint('final',keys)
    assert ck['step']==final['step']
    updates['final']=ck['step']
    check_moments(train['x'],ck['stats'])
    for k,v in ck['stats'].items():
        byte_eq(v,bundle[k],'final '+k)
    for k,v in ck['model'].items():
        byte_eq(v,bundle['selector'][k],'frozen selector '+k)
    scalars=np.column_stack([o['score'],o['gap']]).astype(np.float64)
    byte_eq(scalars.mean(0).astype(np.float32),bundle['mu'],'score/gap means')
    byte_eq(scalars.std(0).clip(1e-6).astype(np.float32),bundle['sd'],'score/gap std')
    proposal=selector(bundle['selector'],bundle,dev['x'])
    features=gate_x(bundle,dev['x'],proposal)
    deploy=arrays('results/router_dev.npz')
    for k,v in proposal.items():
        byte_eq(v,deploy[k],'dev proposal '+k)
    last=checkpoint('gate',keys)
    assert last['history']==gate['history'] and gate['step']==last['step']
    updates['gate']=last['step']
    errors=[]
    for epoch in range(1,last['epoch']+1):
        state=pt('checkpoints/gate/epoch_%02d.pt'%epoch)
        assert state['epoch']==epoch and state['signature']==last['signature']
        h,g=gate_eval(state['model'],features)
        route=np.where(g>0,proposal['u'],0)
        e=float(dev['E'].astype('float64')[np.arange(len(route)),route].mean())
        rec=last['history'][epoch-1]
        assert e==rec['error'] and rec['counts']==np.bincount(route,minlength=21).tolist()
        errors.append(e)
        stopped=epoch-int(np.argmin(errors))-1>=5 or epoch>=30
        assert stopped==(epoch==last['epoch'])
        if epoch==gate['best_epoch']:
            for k,v in state['model'].items():
                byte_eq(v,bundle['gate'][k],'selected gate '+k)
            for k,v in [('h',h),('gate',g),('route',route)]:
                byte_eq(v,deploy[k],'selected dev '+k)
    assert gate['best_epoch']==spec['gate_epoch']==1+int(np.argmin(errors))
    assert gate['best_error']==min(errors)==gate['dev']['Initial']['error']
    return bundle,dict(train=len(keys),dev=len(dev['x']),trajectories=len(identity),missing=len(missing),
        updates=updates,gate_dev_errors=errors,best_epoch=gate['best_epoch'],best_error=min(errors))

def check_ridge(old,test):
    receipt=checked('checks/fit.json')
    new,plan=package('router',test)
    sim=arrays('labels/sim.npz')
    rec=arrays('results/ridge_labels.npz')
    sol=arrays('results/ridge_solutions.npz')
    predictions=arrays('results/ridge_predictions.npz')
    n=len(sim['root'])
    t=sim['split'].astype(str)=='train'
    v=~t
    assert set(sim['split'].astype(str))=={'train','dev'}
    y=sim['R'].astype(np.int64)-sim['R0'].astype(np.int64)
    for k in ('R','R0','u','gate','h','anchor','task'):
        eq(rec[k],sim[k],'collected '+k)
    eq(y,rec['y'],'reward differences')
    assert np.isin(sim['R'],[0,1]).all() and np.isin(sim['R0'],[0,1]).all()
    assert np.isin(sim['R123'][v],[0,1]).all() and (sim['R123'][t]==-1).all()
    same=v&(sim['u']==1)
    eq(sim['R123'][same],sim['R'][same],'123 reuse')
    groups=defaultdict(list)
    for i,r in enumerate(sim['root']):
        groups[r].append(i)
    for idx in groups.values():
        assert len(idx)==3 and sorted(sim['anchor'][idx]//20)==[0,1,2]
        assert all(len(set(sim[k][idx]))==1 for k in ('task','split','R0'))
    by_task=Counter((sim['split'][a[0]],sim['task'][a[0]]) for a in groups.values())
    ntasks=len(set(sim['task']))
    if not test:
        assert n==4608 and ntasks==24 and len(groups)==1536 and t.sum()==3456
        assert len(by_task)==48 and all(m==(48 if str(split)=='train' else 16) for (split,_),m in by_task.items())
    q=np.array([1./(ntasks*by_task[s,c]*len(groups[r])) for s,c,r in zip(sim['split'],sim['task'],sim['root'])])
    byte_eq(q,rec['q'],'hierarchical weights')
    for mask in (t,v):
        assert abs(math.fsum(q[mask])-1.)<1e-13
    proposed=selector(old['selector'],old,sim['x'])
    h,g=gate_eval(old['gate'],gate_x(old,sim['x'],proposed))
    eq(sim['u'],proposed['u'],'intervention proposal')
    byte_eq(h,sim['h'],'hidden replay')
    byte_eq(g,sim['gate'],'initial gate replay')
    for k in ('mean','std','mu','sd','X','P'):
        byte_eq(old[k],new[k],'frozen '+k)
    changed=0
    for head in ('selector','gate'):
        assert old[head].keys()==new[head].keys()
        for k,orig in old[head].items():
            if head=='gate' and k in ('2.weight','2.bias'):
                changed+=int(torch.count_nonzero(orig!=new[head][k]))
            else:
                byte_eq(orig,new[head][k],head+' '+k)
    assert new['gate']['2.weight'].shape==(1,64) and new['gate']['2.bias'].shape==(1,)
    H=h[t].astype('float64')
    mu=np.average(H,axis=0,weights=q[t])
    sd=np.sqrt(np.average((H-mu)**2,axis=0,weights=q[t])).clip(1e-6)
    nearby(mu,sol['mean'],'weighted mean')
    nearby(sd,sol['scale'],'weighted scale')
    Z=np.column_stack(((H-mu)/sd,np.ones(len(H))))
    A=np.sqrt(q[t,None])*Z
    b=np.sqrt(q[t])*y[t]
    reg=np.eye(65)[:64]
    rows=[]
    fp32=[]
    for i,lam in enumerate((.01,.1,1.)):
        assert sol['lam'][i]==lam
        theta=np.linalg.lstsq(np.vstack((A,math.sqrt(lam)*reg)),np.r_[b,np.zeros(64)],rcond=None)[0]
        nearby(theta,sol['theta'][i],'FP64 weighted augmented solve')
        w=sol['theta'][i,:64]/sol['scale']
        raw=np.r_[w,sol['theta'][i,64]-w@sol['mean']]
        nearby(raw,sol['raw64'][i],'fold')
        byte_eq(raw.astype(np.float32),sol['raw32'][i],'folded FP32 parameters')
        param=torch.from_numpy(raw.astype(np.float32))
        scores=torch.cat([F.linear(x,param[:64].reshape(1,64),param[64:]) for x in torch.from_numpy(h).split(1)])[:,0].numpy()
        assert np.isfinite(scores).all()
        byte_eq(scores,predictions['score'][i],'deployed B1 scores')
        eq(np.where(scores>0,proposed['u'],0),predictions['decision'][i],'strict decisions')
        fp32.append(scores)
        use=v&(scores>0)
        row=dict(G=math.fsum(q[use]*y[use]),split_rate=math.fsum(q[use]),accepted=int(use.sum()))
        row['lambda']=lam
        assert all(row[k]==receipt['selection'][i][k] for k in row)
        rows.append(row)
    peak=max(row['G'] for row in rows)
    i=min((j for j,a in enumerate(rows) if peak-a['G']<=1e-12),key=lambda j:(rows[j]['split_rate'],-rows[j]['lambda']))
    assert rows[i]['lambda']==plan['lambda_selected']==receipt['selected']['lambda']
    assert receipt['selection'][i]==receipt['selected'] and receipt['selected']['selected']
    saved=torch.cat((new['gate']['2.weight'].flatten(),new['gate']['2.bias']))
    byte_eq(saved,sol['raw32'][i],'deployed 65 parameters')
    fixed=sim['R123'][v].astype(np.int64)-sim['R0'][v]
    for name,action,response in [('P42',np.zeros(v.sum(),bool),y[v]),('BS2-42',np.ones(v.sum(),bool),fixed),
                                 ('Selector',np.ones(v.sum(),bool),y[v]),('Initial',g[v]>0,y[v]),('R20',fp32[i][v]>0,y[v])]:
        details=receipt['diagnostics'][name]
        assert details['G']==math.fsum(q[v]*action*response) and details['split_rate']==math.fsum(q[v][action])
        assert details['wins']==int(np.sum(action&(response>0))) and details['losses']==int(np.sum(action&(response<0)))
    # Last check deliberately invokes the production loader, after all independent computations.
    from router20 import load_router
    model=load_router('weights/router.pt')
    for j,row in enumerate(torch.from_numpy(sim['x']).split(1)):
        actual=model.details(row)
        assert actual['route'].item()==predictions['decision'][i,j]
        assert actual['gate'].item()==fp32[i][j]
        assert torch.equal(actual['h'][0],torch.from_numpy(h[j]))
        assert torch.equal(actual['scores'][0],torch.from_numpy(proposed['scores'][j]))
    return dict(anchors=n,roots=len(groups),train_nonzero_roots=len(set(sim['root'][t&(y!=0)])),
                dev_nonzero_roots=len(set(sim['root'][v&(y!=0)])),changed_values=changed,allowed_values=65,
                selection=rows,selected=rows[i],deployment=plan['router_sha256'])

@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError('assertions disabled')
    parser=argparse.ArgumentParser()
    parser.add_argument('--fixture',type=Path)
    parser.add_argument('--demo-only',action='store_true')
    args=parser.parse_args()
    test=args.fixture is not None
    if test:
        import os
        path=args.fixture.resolve()
        assert path.parent==(ROOT/'tmp') and path.name.startswith('router_test_')
        os.chdir(path)
    else:
        assert Path.cwd()==ROOT
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    old,demo=check_demo(test)
    report=dict(test=test,demo=demo,calibration=None)
    if not args.demo_only:
        report['calibration']=check_ridge(old,test)
    print(json.dumps(dict(status='PASS',**report),sort_keys=True,allow_nan=False))

if __name__=='__main__':
    main()
