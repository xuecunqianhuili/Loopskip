"""Offline CPU export, native B4 trajectory checks, fresh-process load. No training data path in rollout."""
from common import *
import torch,numpy as np
from devices import require
from adapter.eval_libero import to_libero_actions
INPUT=C/'four_suites.pt'

def inputs():
    sys.path.insert(0,str(UP/'scripts'))
    from precompute_latents import decode_at,resize
    episodes=read(DATA/'episodes.json')
    a=np.load(DATA/'windows.npz')
    ids=[0,53229,120538,173433]
    images=[]
    for i in ids:
        j=int(np.flatnonzero(a['episode_starts']==i)[0])
        views=[]
        for key in ('observation.images.image','observation.images.wrist_image'):
            v=episodes[j]['videos'][key]
            img=decode_at(ROOT/v['path'],[v['from_timestamp']])[0]
            views.append(resize(img,[224,224],antialias=True))
        images.append(torch.cat(views,-1)*2-1)
    obs=dict(images=torch.stack(images),states=torch.as_tensor(a['states'][ids]),prompts=[read(DATA/'prompts.json')[i] for i in a['prompt_id'][ids]])
    assert obs['images'].shape==(4,3,224,448) and obs['states'].shape==(4,8)
    if not INPUT.exists():torch.save(obs,INPUT)
    prev=torch.load(INPUT,weights_only=True)
    for k in obs:assert torch.equal(prev[k],obs[k]) if torch.is_tensor(obs[k]) else prev[k]==obs[k]
    save(C/'four_suites.json',dict(ids=ids,sha256=digest(INPUT)))

def path_for(arm):return STORE/f'{arm}_ep3_merged.pt'
def export(arm):
    from policy09 import TARGETS,payload
    from state09 import verified,publish,contract,hashstate
    path=path_for(arm)
    state=verified(OUT/f'checkpoints/{arm}/ep3_ema.pt')
    assert state['step']==STEPS and state['contract']==contract(arm)
    assert hashstate(state['ema'])==read(C/f'train_{arm}.json')['ema_sha256']
    p=payload()
    for k in TARGETS:
        x=p['student_action'][k+'.weight']+state['ema'][k+'.B']@state['ema'][k+'.A']
        p['student_action'][k+'.weight']=p['mot']['mixtures.action.'+k+'.weight']=x
    p.update(step=STEPS,training_state=dict(ema=True,update=STEPS))
    if not path.with_suffix('.json').exists():publish(path,p)
    assert digest(path)==read(path.with_suffix('.json'))['sha256']
    check_weights(arm)

def check_weights(arm):
    from policy09 import payload
    from state09 import verified
    path=path_for(arm)
    src,dst=payload(),payload(path)
    assert src.keys()==dst.keys() and dst['step']==STEPS and dst['training_state']==dict(ema=True,update=STEPS)
    ema=verified(OUT/f'checkpoints/{arm}/step_{STEPS:05d}.pt')['ema']
    expected={f'blocks.{j}.self_attn.{op}.weight' for j in range(3,9) for op in 'qkvo'}
    changed={}
    other=0
    for group in src:
        if group not in ('student_action','mot','proprio_encoder','step_condition'):
            if group not in ('step','training_state'):assert src[group]==dst[group],group
            continue
        assert src[group].keys()==dst[group].keys()
        for k,w in src[group].items():
            x=dst[group][k]
            assert x.dtype==w.dtype==torch.float32 and x.shape==w.shape
            name=k.removeprefix('mixtures.action.')
            if name not in expected:
                assert torch.equal(x,w),(group,k)
                other+=1
            else:
                z=name[:-7]
                a,b=ema[z+'.A'],ema[z+'.B']
                # Full FP32 equality plus a separate float64 contraction over rank.
                ref=w+torch.mm(b,a)
                assert torch.equal(x,ref) and not torch.equal(w,x)
                if group=='student_action':
                    err=(x.double()-w.double()-torch.einsum('ir,rj->ij',b.double(),a.double())).abs().max().item()
                    assert err<1e-6
                    changed[name]=dict(shape=list(x.shape),max_fp64_error=err,delta=(x-w).norm().item())
    assert set(changed)==expected
    save(C/f'matrices_{arm}.json',dict(status='PASS',unchanged=other,changed=changed,sha256=digest(path)))

def deny(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).absolute()
        if p.is_relative_to(OUT/'cache') or p.is_relative_to(DATA/'observations') or p.name=='windows.npz':
            raise PermissionError('deployment cannot open labels or prepared latent cache')

def resident(native,path):
    if native: from native08 import Resident
    else: from inference import Resident
    return Resident('R09_check',path,8,8,5)

@torch.inference_mode()
def trace(policy):
    assert digest(INPUT)==read(C/'four_suites.json')['sha256']
    obs=torch.load(INPUT,weights_only=True)
    original=policy.net.velocity
    out={}
    for active in (4,3,1):
        batch={k:v.clone() if torch.is_tensor(v) else list(v) for k,v in obs.items()}
        for i in range(active,4):
            batch['images'][i]=policy.pad_image
            batch['states'][i]=torch.as_tensor(policy.pad_state)
            batch['prompts'][i]=policy.pad_prompt
        args=policy.inputs(batch['images'],batch['states'],batch['prompts'])
        steps=[]
        def call(z,tau,*a,**kw):
            v=original(z,tau,*a,**kw)
            steps.append((z,v,kw['native_timestep']))
            return v
        policy.net.velocity=call
        try:p=policy.plan(args)
        finally:policy.net.velocity=original
        assert len(steps)==5
        times,dt=policy.net.parent.infer_action_scheduler.build_inference_schedule(5,p.device,p.dtype,shift_override=1.)
        for i,(z,v,t) in enumerate(steps):
            assert t.eq(times[i]).all()
            u=z+v*dt[i]
            if i<4:assert torch.equal(u,steps[i+1][0])
            else:assert torch.equal(policy.action.backward(u),p)
            out[f'{active}/v{i}']=v.float().cpu()
            out[f'{active}/z{i}']=u.float().cpu()
        assert torch.isfinite(p).all()
        out[f'{active}/physical']=p.cpu()
        out[f'{active}/command']=torch.from_numpy(np.stack([to_libero_actions(row) for row in p.cpu().numpy()]))
    return out
def hashes(out):
    return {k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in out.items()}
def run(mode,arm):
    sys.addaudithook(deny)
    require(int(os.environ['R08_GPU']))
    if mode=='clean':
        path=path_for(arm)
        deployed=resident(True,path)
        assert not any('lora' in k.lower() or 'aux' in k for k in deployed.net.state_dict())
        got=hashes(trace(deployed))
        comp=read(C/f'canonical_{arm}.json')
        assert comp['hashes']==got and comp['sha256']==digest(path)==read(C/f'matrices_{arm}.json')['sha256']
        save(C/f'merge_{arm}.json',dict(comp,status='PASS',clean_pid=os.getpid(),denied_labels=True))
        return
    from policy09 import assign,inject,factors,adapters,INIT,TARGETS
    if mode=='step0':
        p=resident(True,BASE)
        ref=hashes(trace(p))
        del p
        p=resident(False,BASE)
        assert hashes(trace(p))==ref
        action=p.net.student_action
        inject(action);action.cuda().eval()
        groups={}
        for tag in ('C','F'):
            state=torch.load(INIT.with_name('init_'+tag+'.pt'),weights_only=True)
            assign(factors(action),state['lora'])
            for m in adapters(action).values():m.count=0
            got=hashes(trace(p))
            assert got==ref
            counts={k:v.count for k,v in adapters(action).items()}
            assert set(counts.values())=={60}
            groups[tag]=dict(calls=counts,per_velocity=4,bitwise=True)
        save(C/'G1_deploy.json',dict(status='PASS',hashes=ref,groups=groups,active=[4,3,1],labels_denied=True))
    elif mode=='canonical':
        from state09 import verified
        state=verified(OUT/f'checkpoints/{arm}/step_{STEPS:05d}.pt')
        p=resident(False,BASE)
        action=p.net.student_action
        inject(action);action.cuda().eval()
        assign(factors(action),state['ema'])
        head=torch.nn.Sequential(torch.nn.LayerNorm(512),torch.nn.Linear(512,512),torch.nn.SiLU(),torch.nn.Linear(512,512))
        head.load_state_dict(state['head'],strict=True)
        p.net.add_module('disabled_head',head.eval().cuda())
        raw=trace(p)
        del p.net.disabled_head
        assert hashes(raw)==hashes(trace(p))
        with torch.no_grad():
            for k in TARGETS:
                prefix,field=k.rsplit('.',1)
                base=action.get_submodule(k).base
                merged=base.weight.cpu()+torch.mm(state['ema'][k+'.B'],state['ema'][k+'.A'])
                base.weight.copy_(merged)
                setattr(action.get_submodule(prefix),field,base)
        ref=trace(p)
        errors={k:dict(max_abs=(raw[k]-v).abs().max().item(),mse=(raw[k]-v).square().mean().item()) for k,v in ref.items()}
        flips={k:int((raw[k][...,6]!=v[...,6]).sum()) for k,v in ref.items() if k.endswith('command')}
        save(C/f'canonical_{arm}.json',dict(pid=os.getpid(),hashes=hashes(ref),sha256=digest(path_for(arm)),
            disabled_vs_removed_identical=True,unmerged_error=errors,unmerged_grip_flips=flips))
    else:raise ValueError(mode)
if __name__=='__main__':
    op=sys.argv[1]
    if op=='inputs':inputs()
    elif op=='export':export(sys.argv[2])
    elif op=='check':check_weights(sys.argv[2])
    else:run(op,sys.argv[2] if len(sys.argv)>2 else '')
