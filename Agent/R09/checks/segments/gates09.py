"""Independent non-DDP gradient probes. Reduce flat FP32 derivatives once per objective."""
import time,statistics,math,contextlib
from common import *
import model08
from policy09 import Experiment,adapters,load_policy,assign,clone,INIT
from state09 import Optim,hashstate
import torch,torch.distributed as dist

def amp(dev):
    return torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda',cache_enabled=False)
def reduce(x,world):
    if world>1:dist.all_reduce(x);x.div_(world)
    return x
def flat(xs):
    return torch.cat([x.detach().flatten() for x in xs])
def deriv(loss,ps):
    return flat(torch.autograd.grad(loss,ps))
def norm(x):
    v=x.float().norm().item()
    assert math.isfinite(v) and v>1e-10,v
    return v

def assert_exact(x,y):
    assert x.shape==y.shape and x.dtype==y.dtype and hashstate(x)==hashstate(y),(x.shape,y.shape,(x-y).abs().max())
def frozen_hash(net):
    return hashstate({k:p for k,p in net.named_parameters() if not p.requires_grad})
def reference(model,s,dev):
    b=s.batch(1,0)
    orig=load_policy().to(dev).train()
    orig.video.use_gradient_checkpointing=True
    orig.action.use_gradient_checkpointing=False
    targets=[]
    def capture(v,y,m):
        targets.append(y.detach())
        return original(v,y,m)
    original=model08.masked_action_loss
    with torch.random.fork_rng(devices=[dev.index] if dev.type=='cuda' else []):
        torch.manual_seed(SEED)
        b['choice']=torch.randint(4,(4,),device=dev)
        torch.manual_seed(SEED)
        try:
            model08.masked_action_loss=capture
            with amp(dev): base,stats=model08.Policy.forward(orig,b)
        finally:model08.masked_action_loss=original
    tr={}
    with amp(dev):loss,_,actual=model(b,'only',trace=tr)
    assert_exact(stats,actual);assert_exact(loss,base)
    for k,y in zip(['fm','sc'],targets[:2],strict=True): assert_exact(y,tr[k])
    assert not tr['sc'].requires_grad
    return dict(status='PASS',main=loss.item(),stats=stats.tolist(),choices=b['choice'].tolist(),
        target_hashes={k:hashstate(tr[k]) for k in ('fm','sc','d','tau')},step=1,lane=0)

def isolation(model,s,dev):
    b=s.batch(1,0)
    ps=list(model.lora.values())
    hs=list(model.head.parameters())
    out={}
    orig=frozen_hash(model)
    for arm in ['C','F']:
        tr={}
        for m in adapters(model.policy.action).values():m.count=0
        with amp(dev): main,aux,_=model(b,arm,trace=tr)
        calls={k:m.count for k,m in adapters(model.policy.action).items()}
        assert set(calls.values())=={16}
        assert tr['h4'].requires_grad and tr['pred'].requires_grad
        m=norm(deriv(main,ps))
        aux.backward()
        fg=flat([x.grad if x.grad is not None else torch.zeros_like(x) for x in ps])
        if arm=='C':assert not fg.count_nonzero()
        else:norm(fg)
        out[arm]=dict(main_gradient=m,future_gradient=fg.norm().item(),head_gradient=norm(flat([x.grad for x in hs])),
            h4_shape=list(tr['h4'].shape),layers=calls,LoRA_gradient_per_factor={k:None if p.grad is None else p.grad.norm().item() for k,p in model.lora.items()})
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        model.zero_grad(set_to_none=True)
    perm=torch.arange(len(b['action']),device=dev)
    valid=perm[b['future_mask']]
    assert len(valid)>1
    perm[valid]=valid.roll(1)
    for field in ['action','delta']:
        test={}
        with amp(dev): _,v,_=model(dict(b,**{field:b[field][perm]}),'F',trace=test)
        for k in ('h4','pred'):assert_exact(test[k],tr[k])
        if field=='delta':assert v.item()!=aux.item()
        else:assert_exact(v,aux)
        out[field+'_permuted']=v.item()
    out['reference']=aux.item()
    with amp(dev):
        _,v,_=model(dict(b,future_mask=torch.zeros_like(b['future_mask'])),'F')
    assert v.item()==0 and not deriv(v,ps+hs).count_nonzero()
    assert frozen_hash(model)==orig
    return dict(status='PASS',frozen_sha256=orig,arms=out,empty_aux_zero=True)

def ratio(model,s,step,rank,world):
    n,nf=s.counts(step)
    assert nf>0
    ps=list(model.lora.values())
    gm=gf=None
    for lane in range(rank,8,world):
        b=s.batch(step,lane)
        with amp(s.device):m,f,_=model(b,'F',1.)
        a=deriv(m*(world/n),ps)
        z=deriv(f*(world/nf),ps)
        gm=a if gm is None else gm+a
        gf=z if gf is None else gf+z
    u=norm(reduce(gm,world));v=norm(reduce(gf,world))
    return dict(step=step,valid=n,valid_aux=nf,g_main=u,g_future=v,ratio=u/v),gm,gf

def calibrate(model,s,rank,world):
    steps=s.info['calibration_steps']
    assert len(set(steps))==16
    rows=[]
    for i in steps:
        row,_,_=ratio(model,s,i,rank,world)
        rows.append(row)
        if rank==0:print(row)
    lam=.10*statistics.median(x['ratio'] for x in rows)
    assert math.isfinite(lam) and lam>0
    result=dict(status='PASS',rows=rows,world=world,initial=digest(INIT),sampler=digest(OUT/'plans/sampler.json'))
    result['lambda']=lam
    if rank==0:
        path=C/'calibration.json'
        if path.exists():assert read(path)==result
        else:save(path,result)
    return lam

def grad_step(model,s,step,rank,world,arm,lam):
    n,nf=s.counts(step)
    loss=torch.zeros((),device=s.device)
    model.zero_grad(set_to_none=True)
    for lane in range(rank,8,world):
        b=s.batch(step,lane)
        with amp(s.device):m,f,_=model(b,arm,lam)
        val=m*(world/n)
        loss+=val.detach()
        if f is not None:val=val+f*(world/max(1,nf))
        val.backward()
    for group in [list(model.lora.values()),list(model.head.parameters())]:
        if group[0].grad is None: continue
        g=reduce(flat(p.grad for p in group),world)
        torch.nn.utils.vector_to_parameters(g,[p.grad for p in group])
    return reduce(loss,world).item(),flat(x.grad for x in model.lora.values())

def equivalence(model,s,rank,world,lam):
    before=frozen_hash(model)
    init=torch.load(INIT,weights_only=True)
    step=s.info['gradient_probe']
    ref,main,fut=ratio(model,s,step,rank,world)
    _,gc=grad_step(model,s,step,rank,world,'C',lam)
    _,gf=grad_step(model,s,step,rank,world,'F',lam)
    assert_exact(gc,main)
    target=lam*fut
    err=float(((gf-gc)-target).norm()/target.norm())
    assert err<=1.e-4,err
    seq={}
    for tag,arm,weight in [('only','only',0.),('C','C',lam),('C0','C',0.),('F0','F',0.)]:
        model.restore(init)
        opt=Optim(model)
        rows=[]
        for t in (1,2,3):
            loss,g=grad_step(model,s,t,rank,world,arm,weight)
            opt.update(t,weight,arm!='only')
            rows.append(dict(loss=loss,gradient=hashstate(g),lora=hashstate(model.lora),ema=hashstate(opt.ema),
                optimizer=hashstate(opt.opt[0].state_dict())))
        seq[tag]=rows
        assert seq['only']==rows,(tag,rows,seq['only'])
    assert before==frozen_hash(model)
    model.restore(init)
    return dict(status='PASS',threshold=1.e-4,relative_l2=err,comparison=ref,gradient_delta_norm=norm(gf-gc),
                expected_norm=norm(target),sequences=seq,world=world,frozen_unchanged=True)
