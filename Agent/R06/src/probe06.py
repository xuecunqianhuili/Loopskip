"""Read-only diagnostics. The 80 probe windows stay in the optimization data."""
import torch,numpy as np
from collections import defaultdict
from itertools import combinations
from common import *
from devices import require,now
from model06 import FM,load_model,weight_path,masked_action_loss
from data06 import Frames,transfer
from inference import initial_noise
from loopedwam.data.normalizer import load_normalizers
from metrics06 import GROUPS,PAIRS

def distribution(v):
    x=np.asarray(v,dtype=np.float64)
    assert np.isfinite(x).all()
    return dict(mean=float(x.mean()),p50=float(np.median(x)),p90=float(np.quantile(x,.9)),n=len(x))

def relative(new,x):
    return (new.float()-x.float()).flatten(1).norm(dim=1)/(x.float().flatten(1).norm(dim=1)+1.e-8)

def ids_for(ds):
    candidates=torch.nonzero(ds.ends-torch.arange(len(ds))>=32).flatten()
    ids=[]
    for j in range(40):
        valid=candidates[ds.labels[candidates]==j]
        ids.extend(int(valid[len(valid)*p//3]) for p in [1,2])
    assert len(set(ids))==80
    return ids

def grouped(x,y):
    diff=x.float()-y.float()
    for key,slice_ in [('translation',slice(0,3)),('rotation',slice(3,6)),('gripper',slice(6,7)),('all',slice(0,7))]:
        part=diff[:,:,slice_]
        yield f'{key}_l1',part.abs().mean((1,2))
        yield f'{key}_mse',part.square().mean((1,2))
    yield 'gripper_command_mismatch',(torch.sign(1-2*x[:,:,6])!=torch.sign(1-2*y[:,:,6])).float().mean(1)

def cpu_state(tag):
    manifest=read(C/f'{tag}_export.json')
    ck=torch.load(weight_path(tag),map_location='cpu',mmap=True,weights_only=True)
    validate(ck)
    assert ck['name']==tag and manifest['sha256']
    return ck['params']

def compare_groups(w,dw):
    def norms(g):return g.diag().clamp_min(0).sqrt()
    n=norms(w);delta=norms(dw)
    def cos(g,v,i,j):
        return float(g[i,j]/(v[i]*v[j])) if min(v[i],v[j])>0 else None
    pairs={}
    for i,j in PAIRS:
        diff=float((dw[i,i]+dw[j,j]-2*dw[i,j]).clamp_min(0).sqrt())
        pairs[f'{GROUPS[i]}/{GROUPS[j]}']=dict(relative_difference=diff/float(n[i]),
          symmetric_relative_difference=2*diff/float(n[i]+n[j]),difference_fro=diff,
          cosine=cos(w,n,i,j),delta_cosine=cos(dw,delta,i,j))
    return dict(weight_norms=n.tolist(),update_norms=delta.tolist(),relative_update=(delta/n).tolist(),pairs=pairs)

@torch.no_grad()
def untie():
    original=cpu_state('P0')
    chosen=base()
    p1=cpu_state(chosen)
    second=cpu_state('P2')
    assert all(torch.equal(x,second[key]) for key,x in p1.items())
    result=dict(base=chosen,sha256=read(C/'base.json')['sha256'],groups=GROUPS,
                method='All block parameters, CPU float64; ratio ||W_i-W_j||_F / ||W_i||_F. Delta relative to P0.',
                p2_locked_base_tensor_equal=True)
    for side in ('video','action'):
        root=f'mot.mixtures.{side}.blocks.'
        total=torch.zeros(4,4,dtype=torch.float64)
        direction=torch.zeros_like(total)
        layers=[]
        for offset in range(6):
            indices=[3+6*j+offset for j in range(4)]
            prefix=root+str(indices[0])+'.'
            g=torch.zeros_like(total);h=torch.zeros_like(total)
            for name,v in p1.items():
                if not name.startswith(prefix): continue
                suffix=name[len(prefix):]
                keys=[root+str(i)+'.'+suffix for i in indices]
                ref=original[name]
                assert all(torch.equal(ref,original[k]) for k in keys)
                for lo in range(0,v.numel(),262144):
                    part=slice(lo,lo+262144)
                    a=torch.stack([p1[k].reshape(-1)[part] for k in keys]).double()
                    diff=a-ref.reshape(-1)[part].double()
                    g.add_(a@a.T);h.add_(diff@diff.T)
            total.add_(g);direction.add_(h)
            layers.append(dict(layers=[i+1 for i in indices],**compare_groups(g,h)))
        result[side]=dict(by_offset=layers,aggregate=compare_groups(total,direction))
    squared=0.
    for name,p in second.items():
        if name.startswith('blocks_16_21_r2.'):
            _,i,key=name.split('.',2)
            orig=p1['mot.mixtures.action.blocks.'+str(int(i)+15)+'.'+key]
            squared+=(p.double()-orig.double()).square().sum().item()
    result['delta_W_loop_fro']=squared**.5
    save(OUT/'probes_untying_divergence.json',result)
    return result['delta_W_loop_fro']

@torch.inference_mode()
def probe():
    assert os.getenv('TMUX')
    require(int(os.environ['R06_GPU']))
    delta_w=untie()
    model=load_model('P2','cuda')
    data=Frames();indices=ids_for(data);context=data.context('cuda')
    norm=load_normalizers(STATS,'min/max')['action']
    beta=model.loop.b2.sigmoid().float().cpu().numpy()
    params=dict(beta2=dict(mean=float(beta.mean()),std=float(beta.std()),min=float(beta.min()),max=float(beta.max()),
              quantiles={str(p):float(np.quantile(beta,p)) for p in (.05,.25,.5,.75,.95)}),
              B_re=model.loop.B_re.weight.norm().item(),A_re=model.loop.A_re.weight.norm().item(),e2=model.loop.e2.norm().item(),
              delta_W_loop=delta_w)
    store=defaultdict(lambda:defaultdict(list))
    def put(section,key,x):store[section][key].append(x.detach().float().cpu())
    for offset in range(0,80,4):
        b=transfer(data[0,indices[offset:offset+4]],context,'cuda')
        assert not b['pad'].any()
        z0=initial_noise(4,'cuda'); gt=b['action']; ref=norm.backward(gt)
        times,dts=FM.build_inference_schedule(5,z0.device,z0.dtype,shift_override=1.)
        states=[z0,z0]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            cond=model.prefill(b,2)
            for j,(t,dt) in enumerate(zip(times,dts)):
                key=f't{j+1}'
                ts=t.expand(len(gt))
                traj_diag={}
                v1=model.velocity(states[0],ts,cond,1,.2)
                v2=model.velocity(states[1],ts,cond,2,.2,diag=traj_diag)
                v1_matched=model.velocity(states[1],ts,cond,1,.2)
                put(key,'delta2',traj_diag['delta'])
                put(key,'velocity_percent',relative(v2,v1_matched)*100)
                states=[states[0]+dt*v1,states[1]+dt*v2]
                for k,x in enumerate(states,1):
                    for m,q in grouped(norm.backward(x),ref): put(key,f'partial_K{k}_{m}',q)
                # Both predictions and every ablation see exactly the same FM sample.
                noisy=FM.add_noise(gt,b['noise'],ts)
                target=b['noise']-gt
                loss=lambda p:masked_action_loss(p,target,b['pad'])
                weight=FM.training_weight(ts)
                for k in (1,2):
                    native=model.velocity(noisy,ts,cond,k,0.)
                    put(key,f'anchor_K{k}_fm',loss(native))
                    put(key,f'anchor_K{k}_weighted_fm',weight*loss(native))
                    diag={}
                    pred=model.velocity(noisy,ts,cond,k,.2,diag=diag)
                    put(key,f'K{k}_fm',loss(pred))
                    put(key,f'K{k}_weighted_fm',weight*loss(pred))
                    for m,q in grouped(norm.backward(noisy-(ts/1000)[:,None,None]*pred),ref): put(key,f'clean_estimate_K{k}_{m}',q)
                    if k==1: earlier=pred
                    else:
                        put(key,'fm_delta2',diag['delta'])
                        put(key,'fm_velocity_percent',relative(pred,earlier)*100)
                for layer in range(16,22):
                    alt=model.velocity(noisy,ts,cond,2,.2,skip=layer)
                    for m,q in [('velocity_relative_l2',relative(alt,pred)),('delta_fm',loss(alt)-loss(pred)),
                                ('delta_weighted_fm',weight*(loss(alt)-loss(pred)))]:
                        put(key,f'omit_{layer}_{m}',q);put(f'drop{layer}',m,q)
            for k,x in enumerate(states,1):
                for m,q in grouped(norm.backward(x),ref):put(f'ODE_K{k}',m,q)
        print(now(),'windows',offset+4)
    summary={s:{k:distribution(torch.cat(v).numpy()) for k,v in fields.items()} for s,fields in store.items()}
    steps=[dict(index=i+1,time=float(t),**summary[f't{i+1}']) for i,t in enumerate(times)]
    drop={str(i):summary[f'drop{i}'] for i in range(16,22)}
    rank=sorted(drop,key=lambda x:drop[x]['velocity_relative_l2']['mean'],reverse=True)
    result=dict(label='IN_DIST_PROBE',ids=indices,n=80,weights=read(C/'P2_export.json')['sha256'],params=params,steps=steps,
        conditions='2 unpadded windows per prompt; not held out. BF16. ODE reset CPU seed42; physical errors before gripper conversion, command error separately.',
        definitions='delta2 and velocity on K2 trajectory with matched input, d=.2. FM uses epoch-0 anchor noise and common interpolant. anchor_* uses d=0. Other FM and omission use d=.2. Omit one second-pass block only. partial = intermediate state, clean_estimate = x-u*v.',
        physical={k:summary['ODE_'+k] for k in ['K1','K2']},ablation=drop,sensitivity_order=rank)
    save(OUT/'probes_loop_diagnostics.json',result)

if __name__=='__main__': probe()
