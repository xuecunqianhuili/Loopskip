"""G0 loader audit, independent H8 reference, G1-G2 block and K/V read traces."""
import hashlib
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from adapter.eval_libero import to_libero_actions
from common import OUT, STATS, OFFICIAL_STATS_SHA, read, save, digest, SUITES
from devices import MAP, now, require
import inference
import paths11
from loopedwam.models import elastic

R09 = OUT.parent / 'R09'
C3_SHA = '97b565b38afac3a67136cd635339ec099e2e3945b3ed4ecd577d933e28d0875d'
B_LITERAL = [0, 1, 2, 15, 16, 17, 18, 19, 20, 22, 24, 26, 27, 28, 29]
A_LITERAL = [0, 1, 2] + list(range(15, 30))
EXPECTED = dict(S=(4, 5, list(range(30))), C=(4, 2, list(range(30))),
                A=(2, 2, A_LITERAL), B=(2, 2, B_LITERAL))


def raw(t):
    return t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def signature(t):
    return hashlib.sha256(raw(t)).hexdigest()


def same(a,b):
    assert a.shape == b.shape and a.dtype == b.dtype and raw(a)==raw(b)


def g0(policy, path, tag, sha):
    net = policy.net
    payload = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    step = dict(C3=6510, M1=2170)[tag]
    assert payload['step']==step and payload['training_state']['ema'] and payload['training_state']['update']==step
    assert payload['stats_sha256'] == digest(STATS) == OFFICIAL_STATS_SHA
    assert net.parent.proprio_dim == 8 and net.parent.action_dim == 7
    assert all(not p.requires_grad and p.dtype==torch.float32 for p in net.parameters())
    assert not any(tok in name.lower() for name in [*payload,*net.state_dict()]
                   for tok in ('lora','aux','future_head','router'))
    aliases = {}
    for name,t in payload['student_action'].items():
        alt = 'mixtures.action.' + name
        assert payload['mot'][alt].data_ptr()==t.data_ptr()
        aliases[name] = alt
    assert len(aliases)==338
    if tag=='C3':
        old = read(OUT.parent/'R10/checks/deploy_C3_matrices.json')
        assert old['sha256']==sha==C3_SHA and old['aliases']==aliases and len(old['matrices'])==24
    verified = {}
    for g,mod in dict(student_action=net.student_action,step_condition=net.step_condition,
                      proprio_encoder=net.parent.proprio_encoder,mot=net.parent.mot).items():
        tensors = mod.state_dict()
        assert tensors.keys()==payload[g].keys()
        for k,v in tensors.items():
            same(v,payload[g][k])
        verified[g]=len(tensors)
    return dict(status='PASS',tag=tag,step=step,aliases=aliases,verified_tensors=verified,ema=True,
                merged_only=True,no_adapters_or_aux=True,stats_sha256=digest(STATS),
                normalization='min/max',image=[3,224,448],proprio_dim=8,action_dim=7)


def literal_b(net,z,tau,cond,cache,timestep):
    """Independent literal list, same native physical block math. No deployment mask."""
    expert=net.student_action
    embedded=expert.time_embedding(elastic.sinusoidal_embedding_1d(expert.freq_dim,timestep))
    tmod=expert.time_projection(embedded).unflatten(1,(6,expert.hidden_dim))
    tmod=tmod+net.step_condition(torch.full_like(tau,0.5))
    x=expert.action_encoder(z)
    f=expert.get_freqs(8)
    for slot in B_LITERAL:
        idx = net.student.virtual_schedule()[slot][1]
        x=elastic._block(net.student,idx,slot,x,f,tmod,cond[1],*cache,cond[2])
    return expert.post(x)


def outputs(p,steps,physical,n):
    times,dt = p.net.parent.infer_action_scheduler.build_inference_schedule(
        n,physical.device,physical.dtype,shift_override=1.)
    assert len(steps)==n and times.tolist()==([1000.,800.,600.,400.,200.] if n==5 else [1000.,500.])
    out={}
    for i,(z,v,time,d) in enumerate(steps):
        assert d==1/n and time.eq(times[i]).all()
        u=z+v*dt[i]
        if i+1<n:
            same(u,steps[i+1][0])
        else:
            same(p.action.backward(u),physical)
        out[f'v{i}']=v
        out[f'z{i}']=u
    assert physical.shape==(4,8,7) and torch.isfinite(physical).all()
    out['physical']=physical
    cmd=torch.from_numpy(np.stack([to_libero_actions(row) for row in physical.cpu().numpy()]))
    same(cmd[...,6],torch.sign(1-2*physical[...,6]))
    out['command']=cmd
    return out


def reference(p,args,route):
    # Native R09 H8 plan + elastic's own post-aligned loops=2 in A.
    k,n,_=EXPECTED[route]
    p.n=n
    steps=[]
    orig=p.net.velocity
    def call(z,tau,cond,cache,*,loops,d,native_timestep):
        assert loops==4 and d==1/n
        if route=='B':
            v=literal_b(p.net,z,tau,cond,cache,native_timestep)
        else:
            v=orig(z,tau,cond,cache,loops=k,d=d,native_timestep=native_timestep)
        steps.append((z,v,native_timestep,d))
        return v
    with patch.object(p.net,'velocity',call):
        physical=inference.Resident.plan(p,args)
    return outputs(p,steps,physical,n)


class Reads:
    def __init__(self, tensors):
        self.tensors=tensors
        self.slots=[]
    def __getitem__(self,slot):
        self.slots.append(slot)
        return self.tensors[slot]


def deployment(p,args,route,skip_off=False):
    k,n,slots=EXPECTED['A' if skip_off else route]
    p.set_route(route)
    original=paths11.velocity
    parent=p.net.parent
    original_post=parent.mot._post
    video_ids={id(b):i for i,b in enumerate(parent.video_expert.blocks)}
    ids={id(b):i for i,b in enumerate(p.net.student_action.blocks)}
    original_io=p.net.student._build_expert_attention_io
    visual,physical,steps,kreads,vreads,d_values=[],[],[],[],[],[]
    def record(znet,z,tau,cond,cache,**kw):
        keys,values=Reads(cache[0]),Reads(cache[1])
        v=original(znet,z,tau,cond,(keys,values,cache[2]),**kw)
        steps.append((z,v,kw['native_timestep'],kw['d']))
        kreads.append(keys.slots)
        vreads.append(values.slots)
        return v
    def post(block,*a,**kw):
        visual.append(video_ids[id(block)])
        return original_post(block,*a,**kw)
    def call(expert,block,*a,**kw):
        physical.append(ids[id(block)])
        return original_io(expert,block,*a,**kw)
    hooks=[p.net.step_condition.register_forward_pre_hook(lambda m,a:d_values.append(a[0]))]
    ffn=[]
    for idx,b in enumerate(p.net.student_action.blocks):
        hooks.append(b.ffn.register_forward_pre_hook(lambda m,a,i=idx:ffn.append(i)))
    try:
        # Instrument only here. No hooks installed in benchmark or evaluation processes.
        overrides={'B':paths11._plan(2,2,False)} if skip_off else {}
        with patch.object(paths11,'velocity',record),patch.object(parent.mot,'_post',post), \
             patch.object(p.net.student,'_build_expert_attention_io',call),patch.dict(paths11.PLANS,overrides):
            y=p.plan(args)
    finally:
        for h in hooks:
            h.remove()
    out=outputs(p,steps,y,n)
    schedule=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]
    assert p.n==n and p.k==k and visual==schedule
    assert physical==ffn==[schedule[s] for s in slots]*n
    assert len(physical)==dict(S=150,C=60,A=36,B=30)['A' if skip_off else route]
    assert kreads==vreads==[slots]*n
    assert p.calls==list(zip(slots*n,physical))
    assert len(d_values)==n and all(t.eq(1/n).all() for t in d_values)
    return out,dict(video_ids=visual,action_ids=physical,ffn_ids=ffn,k_reads=kreads,v_reads=vreads,
                    d=[float(t[0]) for t in d_values],native_times=[float(t[2][0]) for t in steps],
                    action_calls=len(physical),visual_calls=len(visual))


def feature_test(p,args,clean):
    frame=p.prefill(args,features=True)
    details={name:dict(shape=list(t.shape),dtype=str(t.dtype),sha256=signature(t))
             for name,t in frame.features.items()}
    for r in 'SCAB':
        same(p.act(frame,r),clean[r]['physical'])
    keys,values,mask=frame.cache
    perturbed_k,perturbed_v=list(keys),list(values)
    for i in [21,23,25]:
        perturbed_k[i]=keys[i]+3
        perturbed_v[i]=values[i]-3
    for j in range(30):
        changed=j in (21,23,25)
        assert (raw(keys[j])!=raw(perturbed_k[j]))==changed
        assert (raw(values[j])!=raw(perturbed_v[j]))==changed
    altered=frame._replace(cache=(perturbed_k,perturbed_v,mask))
    delta={}
    for r in 'AB':
        actual=p.act(altered,r)
        expected=clean[r]['physical']
        assert torch.isfinite(actual).all() and (raw(actual)==raw(expected))==(r=='B')
        delta[r]=dict(max_abs=float((actual-expected).abs().max()),before=signature(expected),after=signature(actual))
    return details,dict(slots=[21,23,25],k_change=3,v_change=-3,others_unchanged=True,delta=delta)


@torch.inference_mode()
def run(tag,path):
    idx=int(os.environ['R08_GPU'])
    require(idx)
    assert torch.cuda.device_count()==1 and 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
    assert Path(sys.executable).resolve()==Path(os.environ['EASY']).resolve()
    torch.manual_seed(42)
    np.random.seed(42)
    assert digest(inference.__file__)==digest(R09/'src/inference.py')
    meta=read(R09/'checks/four_suites.json')
    source=R09/'checks/four_suites.pt'
    assert digest(source)==meta['sha256']
    obs=torch.load(source,map_location='cpu',weights_only=True)
    assert tuple(obs['images'].shape)==(4,3,224,448) and tuple(obs['states'].shape)==(4,8)
    sha=digest(path)
    if tag=='C3':
        assert sha==C3_SHA
    else:
        assert tag=='M1' and sha==read(path.with_suffix('.json'))['sha256']
    info=dict(started=now(),gpu=idx,uuid=MAP[idx]['visible'],torch=str(torch.__version__),pid=os.getpid(),
              tag=tag,path=str(path),sha256=sha,plans=paths11.PLANS,obs_meta=meta,suites=SUITES,
              sources={str(f):digest(f) for f in (__file__,paths11.__file__,inference.__file__,
                                                   elastic.__file__,inspect.getfile(elastic.LoopMoT))},
              source=digest(__file__),paths_sha256=digest(paths11.__file__),traces={},history_hashes={})
    p=paths11.Resident(tag,path,route='S')
    info['G0']=g0(p,path,tag,sha)
    print(now(),'G0 PASS',len(info['G0']['aliases']),'aliases')
    for seed in (42,43):
        p.noise_seed=seed
        for active in (4,3,1):
            inputs={k:v.clone() if torch.is_tensor(v) else list(v) for k,v in obs.items()}
            for i in range(active,4):
                inputs['images'][i]=p.pad_image
                inputs['states'][i]=torch.as_tensor(p.pad_state)
                inputs['prompts'][i]=p.pad_prompt
            args=p.inputs(inputs['images'],inputs['states'],inputs['prompts'])
            initial=torch.randn((1,8,7),generator=torch.Generator().manual_seed(seed)).repeat(4,1,1)
            same(args[-1],initial)
            clean={}
            for route in 'SCAB':
                ref=reference(p,args,route)
                result,trace=deployment(p,args,route)
                assert result.keys()==ref.keys()
                for name,t in result.items():
                    same(t,ref[name])
                    if tag=='C3' and route=='S' and seed==42:
                        info['history_hashes'][f'{active}/{name}']=signature(t.float())
                clean[route]=result
                trace.update(bitwise=True,initial_noise=signature(initial),
                             reference={name:signature(t) for name,t in ref.items()},
                             deployed={name:signature(t) for name,t in result.items()})
                info['traces'][f'{seed}/{active}/{route}']=trace
            off,trace=deployment(p,args,'B',skip_off=True)
            for name,t in off.items():
                same(t,clean['A'][name])
            trace.update(bitwise_A=True,deployed={name:signature(t) for name,t in off.items()})
            info['traces'][f'{seed}/{active}/B_skip_off']=trace
            if seed==42 and active==4:
                info['features'],info['perturbation']=feature_test(p,args,clean)
                info['feature_reuse_bitwise']=list('SCAB')
            print(now(),seed,active,'SCAB native, B skip-off PASS')
    if tag=='C3':
        assert info['history_hashes']==read(R09/'checks/merge_C.json')['hashes']
    info.update(finished=now(),status='PASS',G1='PASS',G2='PASS',bitwise=True,
                peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    save(OUT/f'checks/gates_{tag}.json',info)
    print(now(),tag,'PASS',info['peak_GiB'],info['reserved_GiB'])

if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]).resolve())
