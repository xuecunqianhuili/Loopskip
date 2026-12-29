"""Real-valued cost-sensitive policies. No official files or confirmation roots used."""
import torch,numpy as np,json,sys,os,hashlib,io
from pathlib import Path
from evalproto import D,canonical,digest,read,atomic,now
from bundle import BASE,spec,R17,R21
from budget21 import BUDGETS,allocation
from collections import Counter
def predict(fast, q42, slow, eta):
    """Inputs use a common dtype. FP32 here includes both adjustments."""
    a = fast + fast.dtype.type(eta)
    b = slow - slow.dtype.type(eta)
    assert np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(q42).all()
    return np.where((q42 >= a) & (q42 >= b), 42, np.where(a >= b, 39, 45))


def calibrate(fast, q42, slow, plans):
    """Binary search ordered FP32 bit patterns, then both nearest plateau edges.

    For each request cost is nonincreasing in eta. Integer request counts remove
    rounding ambiguity in the primary objective. Two adjacent plateaus bracket 42.
    On each, the point nearest zero is optimal under the secondary objective.
    """
    assert fast.dtype == q42.dtype == slow.dtype == np.float32
    assert fast.shape == q42.shape == slow.shape == plans.shape
    assert len(fast) and (plans > 0).all() and np.issubdtype(plans.dtype, np.integer)
    assert all(np.isfinite(a).all() for a in (fast, q42, slow))
    plans = plans.astype(np.int64)
    total = int(plans.sum())
    # Sign-magnitude ranks put +0 and -0 at the same location, rank 0.
    def value(rank):
        return np.uint32(abs(rank) | ((rank < 0) << 31)).view(np.float32)
    bound = int(np.float32(4 * max(1., *(float(np.abs(a).max()) for a in (fast,q42,slow)))).view(np.uint32))
    seen = {}
    def net(rank):
        if rank not in seen:
            b = predict(fast, q42, slow, value(rank))
            seen[rank] = int(plans[b == 45].sum() - plans[b == 39].sum())
        return seen[rank]
    def first_at_most(target):
        lo, hi = -bound, bound + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if net(mid) <= target:
                hi = mid
            else:
                lo = mid + 1
        return lo
    assert net(-bound) == total and net(bound) == -total
    crossing = first_at_most(0)
    candidates = {0, crossing, crossing - 1}
    plateaus = []
    for rank in (crossing - 1, crossing):
        d = net(rank)
        left, right = first_at_most(d), first_at_most(d - 1) - 1
        nearest = min(right, max(0, left))
        assert left <= rank <= right and net(nearest) == d
        candidates.add(nearest)
        plateaus.append(dict(left=float(value(left)), right=float(value(right)), nearest=float(value(nearest)), net=d))
    winner = min(candidates, key=lambda i: (abs(net(i)), abs(i), i))
    eta = float(value(winner))
    choices = predict(fast, q42, slow, eta)
    counts = [int(plans[choices == b].sum()) for b in BUDGETS]
    assert sum(counts) == total and counts[2] - counts[0] == net(winner)
    neighbors = [dict(eta=float(value(i)), net=net(i)) for i in (winner-1, winner, winner+1)]
    assert neighbors[0]['net'] >= neighbors[1]['net'] >= neighbors[2]['net']
    return dict(eta=eta, dev_counts=counts, dev_mean=42. + 3. * net(winner) / total,
                proportions=[n / total for n in counts], counts=list(allocation(counts)),
                dev_requests=total, dev_anchors=len(plans), dev_constant=sum(n > 0 for n in counts) == 1,
                plateaus=plateaus, neighbors=neighbors, candidates_evaluated=len(seen))


def get_data():
    assert read('checks/data.json')['status']=='PASS'
    lock=read('plans/protocol.json')
    assert lock['signature']==canonical(lock['spec'])
    file=R21/'results/labels.npz'
    assert digest(file)==lock['spec']['archive']['results/labels.npz']
    with np.load(file,allow_pickle=False) as j:
        ok=(j['split']=='train')|((j['split']=='dev')&(j['root_index']<12))
        d={k:j[k][ok] for k in j.files}
    train=d['split']=='train'
    assert train.sum()==5760 and (~train).sum()==1440
    assert np.array_equal(d['R_42'],np.where(d['g']>0,d['R_B'],d['R_A']))
    return d,train

def calibration_data():
    file=D/'checkpoints/calibration.npz'
    if not file.exists():
        r17=torch.load(R17/'weights/router.pt',map_location='cpu',weights_only=True)
        rr=read('plans/dev.json')['waves'];hd=[];roots=[];wave=[];slot=[];proposal=[];score=[];gap=[];hashes={}
        for w,r in enumerate(rr):
            if w%4==3:continue
            f=R17/f"collection/mother/{r['source_wave']:04d}.json"
            v=read(f);assert canonical(v['rows'])==v['sha256']
            hashes[str(f)]=digest(f)
            for i,x in enumerate(v['rows']):
                assert x['root_key']==r['slots'][i]['root_key'] and r['slots'][i]['root_index']<12
                for p in x['plans']:
                    hd.append(p['h']);roots.append(x['root_key']);wave.append(w);slot.append(i)
                    proposal.append(p['proposal']);score.append(p['score']);gap.append(p['gap'])
        h=np.array(hd,np.float32)
        g=h@r17['gate']['2.weight'][0].double().numpy()+r17['gate']['2.bias'][0].item()
        f=io.BytesIO()
        np.savez(f,h=h,g=g.astype('f4'),u=np.array(proposal),score=np.array(score,'f4'),gap=np.array(gap,'f4'),
            root_key=np.array(roots),wave=np.array(wave),slot=np.array(slot))
        assert len(set(roots))==480
        atomic(file,f.getvalue(),raw=True)
        atomic(Path('checks/calibration.json'),dict(status='PASS',roots=480,requests=len(h),sources=hashes,sha256=digest(file)))
    assert digest(file)==read('checks/calibration.json')['sha256']
    with np.load(file,allow_pickle=False) as a:return {k:a[k] for k in a.files}

def xdata(d,kind):
    if kind=='h':return d['h'].astype(float)
    if kind=='hm':
        x=torch.load(R17/'weights/router.pt',map_location='cpu',weights_only=True)['X'].numpy()[d['u']-1]
        return np.c_[d['h'],x,d['score'],d['gap'],d['g'],np.abs(d['g'])].astype(float)
    return d[kind].astype(float)
def ridge(x,y,lam=1.,weights=None):
    assert np.isfinite(x).all() and np.isfinite(y).all()
    w=np.full(len(x),1/len(x)) if weights is None else weights/np.sum(weights)
    mu=w@x;sd=np.maximum(1e-6,(w@(x-mu)**2)**.5)
    z=(x-mu)/sd
    mean=w@y
    gram=z.T@(z*w[:,None])+lam*np.eye(x.shape[1])
    rhs=z.T@((y-mean)*w[:,None])
    coef=np.linalg.solve(gram,rhs)
    err=np.max(abs(gram@coef-rhs))
    assert err<1e-8
    raw=coef/sd[:,None]
    return raw.T,mean-mu@raw,dict(mu=mu.tolist(),scale=sd.tolist(),penalty=lam,means=mean.tolist(),solve_error=float(err))
def layers_export(layers):
    return [(torch.tensor(np.ascontiguousarray(w),dtype=torch.float32),torch.tensor(b,dtype=torch.float32),act) for w,b,act in layers]
def scores(layers,x):
    a=torch.tensor(x,dtype=torch.float32)
    for w,b,act in layers:
        a=torch.nn.functional.linear(a,w,b)
        if act=='linear':pass
        elif act=='silu':a=torch.nn.functional.silu(a)
        elif act=='tanh':a=a.tanh()
        elif act=='relu':a=a.relu()
        elif act=='square':a=a.square()
        elif act=='abs':a=a.abs()
        else:raise ValueError(act)
    return a.numpy()
def describe(d,which,c):
    ref=d['R_42'][which]
    y=np.choose((c-39)//3,[d['R_F'][which],ref,d['R_S'][which]])-ref
    return dict(n=len(c),win=int(sum(y>0)),loss=int(sum(y<0)),roots=len(set(d['root_key'][which][y!=0])),
        net=int(y.sum()),gain_pp=float(y.mean()*100),mean=float(c.mean()),n39=int(sum(c==39)),n45=int(sum(c==45)))
def export(name,method,d,tr,kind,layers,traininfo,source,custom=None,select=None):
    cal=calibration_data()
    model={'input':kind,'layers':layers_export(layers)}
    if select is not None:model['select']=torch.tensor(select,dtype=torch.long)
    def xs(data):
        a=xdata(data,kind)
        return a if select is None else a[:,select]
    dev=scores(model['layers'],xs(cal));q=scores(model['layers'],xs(d))
    info=calibrate(*dev.T,np.ones(len(dev),int)) if custom is None else custom(dev)
    eta=np.float32(info['eta'])
    c=predict(*q.T,eta)
    cc=predict(*dev.T,eta)
    assert np.all(np.isfinite(dev))
    f=io.BytesIO();torch.save(model,f)
    path=f'weights/{name}.pt'
    atomic(D/path,f.getvalue(),raw=True)
    stats=dict(method=method,train=traininfo,train_fit=describe(d,tr,c[tr]),dev_anchor=describe(d,~tr,c[~tr]),
               calibration=info,input=kind,params=sum(w.numel()+b.numel() for w,b,_ in model['layers']),
               calibration_roots=len(set(cal['root_key'])),calibration_sha256=digest(D/'checkpoints/calibration.npz'))
    atomic(D/f'checks/train_{name}.json',stats)
    raw=io.BytesIO()
    np.savez(raw,branch_key=d['branch_key'],scores=q,choices=c,dev_scores=dev,dev_choice=cc)
    atomic(D/f'checkpoints/pred_{name}.npz',raw.getvalue(),raw=True)
    signs={p:digest(D/p) for p in [*source,'src/learn.py','src/dynamicb.py','src/bundle.py','src/paths21.py','src/dynamic21.py',
             'src/budget21.py','env.sh','plans/protocol.json','checks/data.json',f'checks/train_{name}.json',f'checkpoints/pred_{name}.npz']}
    package=dict(name=name,parent=BASE,protocol=read('plans/protocol.json')['signature'],path=path,method=method,
        source=signs,router_sha256=digest(D/path),eta=float(eta),counts=info['counts'],calibration=info)
    atomic(D/f'weights/{name}.json',dict(package,signature=canonical(package)))
    print(name,method,stats['train_fit'],stats['dev_anchor'],info['dev_counts'],info['dev_mean'],spec(name)['signature'],flush=True)
def first():
    d,tr=get_data();f,s,r=[d[k].astype(float)[tr] for k in ('R_F','R_S','R_42')]
    y=np.column_stack([f*(1-r), (1-f)*r, s*(1-r)*(1-f), (1-s)*r])
    w,b,info=ridge(xdata(d,'h')[tr],y)
    # All labels have natural frequency. A shared rescue can be realized at the lower cost.
    # Weigh an avoidable loss 25% more heavily than a potential rescue.
    transform=np.array([[1,-1.25,0,0],[0,0,0,0],[0,0,1,-1.25]])
    info.update(targets=['F rescue','F harm','S unique rescue','S harm'],events=y.sum(0).tolist(),transform=transform.tolist())
    export('C1','Four risk and rescue targets, omit redundant Slow rescues, asymmetric loss x1.25, ridge 1 on h',d,tr,'h',
        [(transform@w,transform@b,'linear')],info,[])
if __name__=='__main__':first()
