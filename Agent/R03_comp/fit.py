"""Train only the compensation module. One fixed final epoch, no model selection."""
import json, time, os, hashlib
from pathlib import Path
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F
from loopskip.wam.compensation import Adapter
from features import OUT,save
torch.cuda.set_device(0)
assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==os.environ['CUDA_VISIBLE_DEVICES']
torch.manual_seed(42)
start=time.time()
spec=json.loads((OUT/'split.json').read_text())
bundles=[torch.load(f,weights_only=True) for f in sorted((OUT/'features').glob('*.pt'))]
x={k:torch.cat([row[k] for row in bundles]).cuda() for k in bundles[0]}
assert x['idx'].tolist()==spec['anchors']
assert x['valid'][:spec['train_windows']].sum().item()==253188
assert x['valid'][spec['train_windows']:].sum().item()==24525
del bundles
fixed_head=nn.Linear(512,7)
fixed_head.load_state_dict(torch.load(OUT/'frozen_head.pt',weights_only=True))
fixed_head=fixed_head.cuda().eval().requires_grad_(False)
act=x['active']
ok=x['valid']&act[:,None]
use=ok & ((x['at']-x['target']).square().mean(-1)<(x['aj']-x['target']).square().mean(-1))
h_target=(x['orig']+use[:,:,None].float()*(x['ref']-x['orig'])).detach()
train=torch.arange(len(act),device='cuda')<spec['train_windows']
scale=x['orig'][ok & train[:,None]].square().mean().sqrt().item()
assert scale>0 and torch.isfinite(h_target).all()
weights={k:v.clone() for k,v in fixed_head.state_dict().items()}
meta=dict(train=dict(),valid=dict(),hidden_scale=scale,seed=42,epochs=12,batch=256,lr=1e-3,min_lr=1e-4,
          weight_decay=.01,huber_delta=.1,teacher='j32 G6 from same z',started=start)
for k,mask in [('train',train),('valid',~train)]:
    valid=ok & mask[:,None]
    n=int(valid.sum())
    assert 0<n and n==int(x['valid'][act & mask].sum())
    stats=meta[k]
    stats.update(windows=int(mask.sum()),episodes=len(spec[k+'_episodes']),
                 positions=int(x['valid'][mask].sum()),eligible_windows=int((act&mask).sum()),
                 eligible_positions=n,teacher_preferred=int(use[mask].sum()),teacher_rate=use[mask].sum().item()/n,
                 bypass_fast12=int((mask&~x['full']).sum()),bypass_g6=int((mask&(x['paths'][:,1]==6)).sum()),
                 hidden_rms=x['orig'][valid].square().mean().sqrt().item(),
                 reference_rms=x['ref'][valid].square().mean().sqrt().item(),
                 delta_rms=(x['ref']-x['orig'])[valid].square().mean().sqrt().item(),
                 teacher_target_rms=(h_target-x['orig'])[valid].square().mean().sqrt().item(),
                 action_huber=F.huber_loss(x['aj'][valid],x['target'][valid],delta=.1).item(),
                 feature_loss=((h_target-x['orig'])[valid]/scale).square().mean().item())
    stats['paths']=dict(Counter('/'.join(map(str,g)) for g in x['paths'][mask].tolist()))
    for same in (False,True):
        z=valid & ((x['paths'][:,0]==x['paths'][:,1])==same)[:,None]
        stats['same' if same else 'switch']=dict(valid=int(z.sum()),preferred=int((z&use).sum()))
    print(k,json.dumps(stats))
# Match the two hidden gradients once at identity. The frozen 512->7 head
# is token-local, so both derivatives are analytic. Exclude all validation,
# bypassed and padded positions. Never recompute the weight after this point.
with torch.no_grad():
    selected=ok & train[:,None]
    grad_f=(2/(512*scale**2))*(x['orig'][selected]-h_target[selected])
    grad_a=(-.5/7)*((x['aj'][selected]-x['target'][selected]).clamp(-.1,.1) @ fixed_head.weight)
    rf=grad_f.square().mean().sqrt().item()
    ra=grad_a.square().mean().sqrt().item()
    alpha=ra/rf
    assert ra>0 and rf>0 and torch.isfinite(torch.tensor(alpha))
    meta.update(feature_gradient_rms=rf,action_gradient_rms=ra,feature_weight=alpha)
    print('single train-only gradient normalization',rf,ra,alpha)
    del grad_f,grad_a
adapter=Adapter(scale).cuda()
meta['parameters']=sum(p.numel() for p in adapter.parameters())
tr_ids=(train&act).nonzero().flatten()
va_ids=((~train)&act).nonzero().flatten()
steps=(len(tr_ids)+255)//256
opt=torch.optim.AdamW(adapter.parameters(),lr=1e-3,weight_decay=.01)
schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=12*steps,eta_min=1e-4)
updates=0
def objective(row):
    base=x['orig'][row]
    mask=x['valid'][row]
    z=x['z'][row,:10]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        hidden=adapter(base,x['paths'][row])
        pred=z-.5*fixed_head(hidden).float()
    feat=((hidden-h_target[row])/scale).square().mean(-1)
    demo=F.huber_loss(pred,x['target'][row],reduction='none',delta=.1).mean(-1)
    n=mask.sum()
    masses=torch.stack([(feat*mask).sum(),(demo*mask).sum(),n])
    return (alpha*masses[0]+masses[1])/n,masses.detach()

# Reproduce the frozen projection for the training samples before the first update.
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    subset=tr_ids[:256]
    h=adapter(x['orig'][subset],x['paths'][subset])
    assert torch.equal(h,x['orig'][subset])
    estimated=x['z'][subset,:10]-.5*fixed_head(h).float()
    meta['zero_head_regrouped_max_abs']=(estimated-x['aj'][subset]).abs().max().item()
print('zero projection same head different batch',meta['zero_head_regrouped_max_abs'])
trace=[]
for epoch in range(1,13):
    entry=dict(epoch=epoch)
    adapter.train()
    losses=torch.zeros(3,device='cuda')
    for ids in tr_ids[torch.randperm(len(tr_ids),device='cuda')].split(256):
        opt.zero_grad(set_to_none=True)
        loss,agg=objective(ids)
        loss.backward()
        opt.step()
        schedule.step()
        updates+=1
        losses.add_(agg)
    train_stats=losses.tolist()
    adapter.eval()
    with torch.no_grad():
        losses.zero_()
        for ids in va_ids.split(256):
            _,agg=objective(ids)
            losses.add_(agg)
    valid_stats=losses.tolist()
    for k,a in [('train',train_stats),('valid',valid_stats)]:
        assert int(a[2])==meta[k]['eligible_positions']
        entry[k]=dict(feature=a[0]/a[2],action_huber=a[1]/a[2])
    entry.update(updates=updates,lr=schedule.get_last_lr()[0])
    print(json.dumps(entry,allow_nan=False))
    trace.append(entry)
assert updates==steps*12 and all(torch.equal(weights[k],v) for k,v in fixed_head.state_dict().items())
assert all(p.isfinite().all() for p in adapter.parameters())
meta.update(updates=updates,elapsed=time.time()-start,epochs_log=trace,torch=str(torch.__version__),
            gpu=os.environ['CUDA_VISIBLE_DEVICES'])
assert not (OUT/'adapter.pt').exists()
save(dict(epoch=12,updates=updates,identity='15bd96a62c456c2cf3507b6d8d8978d2',
          state_dict={k:v.detach().cpu() for k,v in adapter.state_dict().items()}),OUT/'adapter.pt')
meta['sha256']=hashlib.sha256((OUT/'adapter.pt').read_bytes()).hexdigest()
(OUT/'metrics.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
print('frozen',meta['sha256'],meta['updates'],meta['parameters'],meta['elapsed'])
