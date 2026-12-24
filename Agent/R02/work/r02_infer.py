"""R02 mixed-path inference for a single shared frozen student and Joint heads."""
from __future__ import annotations
import os
from pathlib import Path
from time import perf_counter
import hashlib
import numpy as np
import torch

from loopskip.wam.policy import WAMSkipPolicy,DEFAULT_PROMPT
from loopskip.wam.batched import groups,dispatch
from loopskip.wam.model import ACTION_GEAR_DEPTHS,ACTION_GEAR_SLOTS,VIDEO_FAST_SLOTS,VIDEO_FULL_SLOTS
from loopskip.wam.router import wam_joint_features,wam_video_gate_features

HERE=Path(__file__).resolve().parent
PARENT=HERE.parents[2]
STUDENT=PARENT/'outputs/wam_libero/h8_e8_stage1_skip7/final.pt'
JOINT=PARENT/'outputs/wam_libero/h8_e8_stage2_routers/joint.pt'
STATS=HERE/'data/prepared/libero/dataset_stats.json'
TEXT=HERE/'data/prepared/libero/text'
WAN=HERE/'checkpoints/Wan2.1-T2V-1.3B'
VAE=WAN/'Wan2.1_VAE.pth'
LABELS=('A','G6','Joint','JointFull')
STATIC={'A':4,'G6':6}

def load_policy(device='cpu'):
    p=WAMSkipPolicy(str(STUDENT),str(STATS),str(VAE),str(WAN),
                    router_path=str(JOINT),mode='router',steps=2,video_mode='auto',
                    epsilon=(.08,.16),video_threshold=.12,fixed_noise=True,seed=42,
                    device=device,text_cache=str(TEXT))
    assert p.payload['ema_trainable'] and (p.action_horizon,p.exec_prefix)==(8,8)
    assert p.router.family=='joint' and p.video_gate is not None and p.model.enable_fast_video
    return p

def _ms(start):
    return 1000*(perf_counter()-start)

def _route(policy,x,values,states,tau,contact,mode):
    feat=wam_joint_features(x,values[0],states,tau,tau.new_full(tau.shape,.5),contact,
                            exec_prefix=policy.exec_prefix)
    # Same threshold calculation as WAMDepthRouter.select_gear. Retain scores
    # and margins from this call so the audit need not run a second MLP.
    errors,_=policy.router(feat)
    assert policy.router.gears.tolist()==list(range(7))
    allowed=4 if mode=='fast12' else 7
    threshold=policy.epsilon[0]+tau.float()*(policy.epsilon[1]-policy.epsilon[0])
    eligible=errors[:,:allowed]<=threshold[:,None]
    eligible[:,-1]=True
    ids=eligible.long().argmax(1)
    return ids.tolist(),errors.tolist(),threshold.tolist()

@torch.inference_mode()
def predict_mixed(policy,inputs,labels):
    """inputs follows loopskip.wam.batched; labels has one policy per input."""
    begin=perf_counter()
    assert len(inputs)==len(labels)>0 and set(labels)<=set(LABELS)
    assert policy.fixed_noise and policy.steps==2 and policy.seed==42
    assert policy.decision_mode=='error_threshold' and tuple(policy.epsilon)==(.08,.16)
    assert policy.router.family=='joint' and (policy.action_horizon,policy.exec_prefix)==(8,8)
    imgs,raw_states,instructions,deltas=zip(*inputs)
    model,b=policy.model,len(inputs)
    device=policy.device
    states=policy.normalizer['state'].forward(torch.as_tensor(np.asarray(raw_states,dtype=np.float32)))
    states=states.reshape(b,-1).to(device,torch.float32)
    contact=torch.tensor(deltas,device=device,dtype=torch.float32)
    text=[policy.text(DEFAULT_PROMPT.format(task=t)) for t in instructions]
    contexts=torch.stack([c.squeeze(0) for c,_ in text]).to(device,torch.float32)
    masks=torch.stack([m.reshape(-1) for _,m in text]).to(device,torch.bool)
    # The benchmark reinitializes an independent CPU generator per query.
    noise=torch.cat([torch.randn((1,policy.action_horizon,policy.action_dim),
        generator=torch.Generator(device='cpu').manual_seed(policy.seed),dtype=torch.float32) for _ in inputs])
    noise_sha=hashlib.sha256(noise[0].numpy().tobytes()).hexdigest()
    noise=noise.to(device)
    result=torch.empty_like(noise)
    out=[None]*b
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        t0=perf_counter()
        latents=model.parent.encode_image(torch.stack(imgs).to(device,torch.float32))
        vae_ms=_ms(t0)
        modes=['full30']*b
        scores=[None]*b
        joint=[i for i,v in enumerate(labels) if v=='Joint']
        gate_ms=0.
        if joint:
            t0=perf_counter()
            idx=torch.tensor(joint,device=device)
            features=wam_video_gate_features(latents[idx],states[idx],contact[idx])
            estimate=policy.video_gate(features)
            for i,score,fast in zip(joint,estimate.tolist(),(estimate<=policy.video_threshold).tolist()):
                scores[i]=score
                if fast:modes[i]='fast12'
            gate_ms=_ms(t0)
        for mode,ids in groups(modes):
            g=len(ids)
            t0=perf_counter()
            ix=torch.tensor(ids,device=device)
            def take(v):return v if g==b else v.index_select(0,ix)
            state,contacts,z=take(states),take(contact),take(noise)
            sample={'first_frame_latents':take(latents),'proprio':state[:,None],
                    'context':take(contexts),'context_mask':take(masks)}
            ctx,mask,keys,vals,attn=model.prefill(sample,video_mode=mode)
            cache=(keys,vals,attn)
            cond=model.conditioning(model.student_action,ctx,mask)
            video_ms=_ms(t0)
            times,dts=model.parent.infer_action_scheduler.build_inference_schedule(2,device,z.dtype,shift_override=1.)
            gears_per_row=[[] for _ in ids]
            routes_per_row=[[] for _ in ids]
            route_ms=action_ms=0.
            dynamic=[j for j,i in enumerate(ids) if labels[i] not in STATIC]
            dyn_idx=torch.tensor(dynamic,device=device,dtype=torch.long)
            for native,dt in zip(times,dts):
                t0=perf_counter()
                tau=(native/1000.).expand(g)
                tmod=model.base_tmod(tau,d=.5,video_mode=mode,native_timestep=native.expand(g))
                x=model.forward_prelude_slot0(z,tmod,cond,cache)
                selected=[STATIC.get(labels[i]) for i in ids]
                metadata=[{} for _ in ids]
                action_ms+=_ms(t0)
                if dynamic:
                    t0=perf_counter()
                    gears,errors,thresholds=_route(policy,x[dyn_idx],(vals[0][dyn_idx],),state[dyn_idx],
                                                   tau[dyn_idx],contacts[dyn_idx],mode)
                    for j,gear,errors_i,eps in zip(dynamic,gears,errors,thresholds):
                        selected[j]=gear
                        metadata[j]={'errors':errors_i,'epsilon':eps,'chosen_margin':eps-errors_i[gear]}
                    route_ms+=_ms(t0)
                t0=perf_counter()
                vel=dispatch(model,x,tmod,cond,cache,selected)
                z=z+vel*dt
                action_ms+=_ms(t0)
                for j,gear in enumerate(selected):
                    gears_per_row[j].append(gear)
                    slots=ACTION_GEAR_SLOTS[gear]
                    assert all(keys[k] is not None and vals[k] is not None for k in slots)
                    routes_per_row[j].append(dict(tau=float(tau[j]),gear=gear,slots=list(slots),
                        action_group=selected.count(gear),**metadata[j]))
            for j,i in enumerate(ids):
                result[i]=z[j]
                gears=gears_per_row[j]
                depths=[ACTION_GEAR_DEPTHS[t] for t in gears]
                out[i]=dict(policy=labels[i],inference_batch=b,video_batch=g,video_mode=mode,
                    video_slots=list(VIDEO_FAST_SLOTS if mode=='fast12' else VIDEO_FULL_SLOTS),
                    video_gate_used=scores[i] is not None,video_gate_score=scores[i],
                    video_depth=12 if mode=='fast12' else 30,action_gears=gears,action_depths=depths,
                    mean_action_depth=sum(depths)/len(depths),total_action_blocks=sum(depths),
                    routes=routes_per_row[j],noise_sha256=noise_sha,vae_ms=vae_ms,
                    video_prefill_ms=video_ms,router_ms=(route_ms if labels[i] not in STATIC else 0.)
                    +(gate_ms if labels[i]=='Joint' else 0.),action_denoise_ms=action_ms)
    norm=result.float().cpu()
    actions=policy.normalizer['action'].backward(norm).numpy()
    total_ms=_ms(begin)
    assert np.isfinite(actions).all() and actions.shape==(b,8,7)
    for i,row in enumerate(out):row.update(total_ms=total_ms,normalized=norm[i].tolist())
    return list(zip(actions,out))

predict_many=predict_mixed
