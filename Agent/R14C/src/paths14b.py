"""R14C static F5-only inference. Original slots and unmodified scheduler."""
import hashlib
import os
from pathlib import Path
from typing import NamedTuple
import torch
from inference import Resident as Original, DEFAULT_PROMPT
from common import read
from loopedwam.models import elastic
from loopedwam.models.scheduler import WanContinuousFlowMatchScheduler

OUT=Path(__file__).resolve().parents[1]
WEIGHT=OUT.parent/'R10F/weights/F5_ep5_merged.pt'
SHA='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
PHYS=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]
J='123456'
pre = (0,1,2)
d12 = pre+tuple(range(21,30))
d24 = pre+tuple(range(9,30))
d30 = tuple(range(30))
# Full original-slot tuples are the keys. The two 15-call paths are different.
NAMES={d12:'D12',d24:'D24',d30:'D30',
       pre+(9,10,11)+tuple(range(21,30)):'R2A',pre+tuple(range(12,30)):'R2B',
       pre+(3,4,5)+tuple(range(21,30)):'R1A',pre+tuple(range(6,30)):'R1B'}
SLOTS={v:k for k,v in NAMES.items()}
MASKS={v:tuple(''.join(str(j+1) for j in range(6) if i+j in k) for i in (3,9,15,21)) for k,v in NAMES.items()}
MATRIX={'F150':['D30']*5,'P90-B':['D12']*3+['D24','D30'],'BS5-90':['D12','D12','R2A','R2B','D30'],
        'F60':['D30']*2,'P42':['D12','D30'],'BS2-42':['R1A','R1B']}
CASES=tuple(MATRIX)
_scheduler=WanContinuousFlowMatchScheduler(num_train_timesteps=1000,shift=1.)
_TIME={n:_scheduler.build_inference_schedule(n,'cpu',torch.float32,shift_override=1.) for n in (2,5)}


def _slots(label):
    return list(SLOTS[label])


def plan_for(route):
    modes=MATRIX[route]
    n=len(modes)
    slots=[_slots(m) for m in modes]
    visited=[sum(bool(mask) for mask in MASKS[m]) for m in modes]
    t,dt=_TIME[n]
    return dict(N=n,d=1/n,K=visited[0] if len(set(visited))==1 else visited,
                steps_slots=slots,action_blocks=sum(map(len,slots)),depths=list(map(len,slots)),
                modes=list(modes),masks=[list(MASKS[m]) for m in modes],
                schedule=[dict(t=float(t[j]),d=1/n,dt=float(dt[j])) for j in range(n)])


def velocity(net, z, tau, cond, cache, *, slots, d, native_timestep, trace=None):
    """Adapted from R11 paths11.velocity, with inference-only execution."""
    mot, expert = net.student, net.student_action
    _, mask, text_kv = cond
    t = expert.time_embedding(elastic.sinusoidal_embedding_1d(expert.freq_dim, native_timestep))
    tmod = expert.time_projection(t).unflatten(1, (6, expert.hidden_dim))
    tmod = tmod + net.step_condition(tau.new_full(tau.shape, d))
    x = expert.action_encoder(z)
    freqs = expert.get_freqs(z.shape[1])
    schedule = mot.virtual_schedule()
    for slot in slots:
        physical = schedule[slot][1]
        x = elastic._block(mot, physical, slot, x, freqs, tmod, mask, *cache, text_kv)
        if trace is not None:
            trace.append((slot, physical))
    return expert.post(x)


class Frame(NamedTuple):
    z: torch.Tensor
    cond: tuple
    cache: tuple


class Resident(Original):
    def __init__(self, case='F150', path=WEIGHT, h=8, e=8, n=5, device='cuda:0',
                 slots=None, noise_seed=42, route=None):
        route=route or case
        assert Path(path).resolve()==WEIGHT and noise_seed==42 and n in (5,plan_for(route)['N'])
        header=read(WEIGHT.with_suffix('.json'))
        assert header['sha256']==SHA and header['step']==10850 and WEIGHT.stat().st_size==header['bytes']
        assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
        super().__init__(case,WEIGHT,h,e,5,device=device,slots=slots,noise_seed=42)
        assert all(not p.requires_grad for p in self.net.parameters())
        assert not any('lora' in k.lower() or 'aux' in k or 'future_head' in k for k in self.net.state_dict())
        for mot in (self.net.student,self.net.parent.mot):
            assert [b[1] for b in mot.virtual_schedule()]==PHYS
        self.set_route(route)

    def set_route(self,route):
        self.spec=plan_for(route)
        self.path_key=tuple(map(tuple,self.spec['steps_slots']))
        self.route,self.k,self.n=route,self.spec['K'],self.spec['N']

    @torch.inference_mode()
    def prefill(self,args,events=None):
        images,state,ctx,mask,z=args
        assert images.shape==(len(z),3,224,448) and state.shape==(len(z),8)
        assert z.shape==(len(state),8,7)
        net,parent=self.net,self.net.parent
        if events is not None:events[0].record()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            latents=parent.encode_image(images)
            if events is not None:events[1].record()
            context,cm=parent._append_proprio_to_context(ctx,mask,self.state.forward(state))
            video=parent.video_expert.prepare(
                x=latents,timestep=latents.new_zeros(len(latents)),context=context,
                context_mask=cm,action=None,fuse_vae_embedding_in_latents=True)
            length=video[0].shape[1]
            att=parent._build_mot_attention_mask(length,8,video[9],latents.device)
            keys,values=parent.mot.prefill_video_cache_tensor(
                video[0],video[5],video[2],video[3],video[4],att[:length,:length])
            assert len(keys)==len(values)==30
            emb=net.student_action.text_embedding(context)
            cond=(emb,cm[:,None,:].expand(-1,8,-1),elastic.cache_text_kv(net.student_action,emb))
            if events is not None:events[2].record()
        return Frame(z,cond,(keys,values,att[length:,:]))

    @torch.inference_mode()
    def act(self,frame,events=None,details=None):
        z,cond,cache=frame
        self.calls=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            times,deltas=self.net.parent.infer_action_scheduler.build_inference_schedule(
                self.n,z.device,z.dtype,shift_override=1.)
            for j,slots in enumerate(self.path_key):
                z0=z
                tau=(times[j]/1000).expand(len(z))
                v=velocity(self.net,z,tau,cond,cache,slots=slots,d=self.spec['d'],
                           native_timestep=times[j].expand(len(z)),trace=self.calls if getattr(self,'trace_calls',True) else None)
                z=z+v*deltas[j]
                if details is not None:details.append((times[j],deltas[j],z0,v,z))
            if events is not None:events[3].record()
        self.last_normalized=z
        physical=self.action.backward(z)
        if events is not None:events[4].record()
        return physical

    def plan(self,args,events=None,details=None):
        return self.act(self.prefill(args,events),events,details)

    @torch.inference_mode()
    def predict_many(self,inputs,keys):
        outputs=super().predict_many(inputs,keys)
        ids=sum(self.spec['steps_slots'],[])
        assert self.calls==[(i,PHYS[i]) for i in ids]
        assert self.last_normalized.dtype==torch.float32 and self.last_normalized.shape==(4,8,7)
        self.normalized_sha256=[hashlib.sha256(t.tobytes()).hexdigest() for t in self.last_normalized.cpu().numpy()]
        for _,meta in outputs:
            meta.update(**self.spec,route=self.route,visual_slots=ids,physical_ids=[p for _,p in self.calls],
                        normalized_sha256=self.normalized_sha256[meta['slot']])
        return outputs
