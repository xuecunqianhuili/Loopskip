"""Frozen R10F F5 inference. The slot numbers index the original 30 video K/V pairs."""
import os
from pathlib import Path
from typing import NamedTuple
import torch
from inference import Resident as Original, DEFAULT_PROMPT
from common import read, digest
from loopedwam.models import elastic

OUT = Path(__file__).resolve().parents[1]
R10 = OUT.parent / 'R10F'
WEIGHT = R10 / 'weights/F5_ep5_merged.pt'
SHA = '4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
J = '123456'
PHYS = [0,1,2] + [3,4,5,6,7,8] * 4 + [9,10,11]


def plan_for(route):
    """Lists of zero-based original slots in scheduler call order."""
    name,*args = route.split('_')
    if name in ('F36','E30','L30','K11','F150','B30','empty5'):
        assert not args
        masks = {'F36':[J,J], 'E30':[J,''], 'L30':['',J], 'K11':['',''],
                 'F150':[J]*5, 'B30':[J,J], 'empty5':['']*5}[name]
    elif name == 'O30':
        assert len(args)==2
        masks = args
    else:
        u, = args
        assert name in ('X30','R30','X138','R138') and len(u)==3
        v = ''.join(b for b in J if b not in u) if name.startswith('X') else u
        masks = [u,v] if name.endswith('30') else [u,u,J,v,v]
    n = len(masks)
    start = list(range(3 if n==2 else 15))
    end = [22,24,26,27,28,29] if name=='B30' else list(range(21,30))
    assert all(''.join(b for b in J if b in m)==m for m in masks)
    slots = [start+[14+int(b) for b in m]+end for m in masks]
    return dict(K=2 if n==2 else 4, N=n, d=1/n, steps_slots=slots,
                action_blocks=sum(map(len,slots)))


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
    features: dict


def _video_with_taps(mot, video, attention, features):
    # Same operations as LoopMoT.prefill_video_cache_tensor. Capture after residual+FFN.
    x = video[0]
    expert = mot.mixtures['video']
    keys, values = [], []
    for slot, (_, physical) in enumerate(mot.virtual_schedule()):
        block = expert.blocks[physical]
        io = mot._build_expert_attention_io(expert, block, x, video[5], video[2])
        mixed = mot._mixed_attention(*io[:3], attention)
        keys.append(io[1])
        values.append(io[2])
        x = mot._post(block, io, mixed, video[3], video[4])
        if slot in (20, 26):
            features[f'video_loop_{3 if slot == 20 else 4}'] = x
    return keys, values


class Resident(Original):
    def __init__(self, case='F5', path=WEIGHT, h=8, e=8, n=5, device="cuda:0",
                 slots=None, noise_seed=42, route='F36'):
        assert Path(path).resolve()==WEIGHT and noise_seed==42 and n in (5,plan_for(route)['N'])
        header = read(WEIGHT.with_suffix('.json'))
        assert header['sha256']==SHA and header['step']==10850 and WEIGHT.stat().st_size==header['bytes']
        assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
        super().__init__(case, WEIGHT, h, e, 5, device=device, slots=slots, noise_seed=42)
        assert all(not p.requires_grad for p in self.net.parameters())
        assert not any('lora' in k.lower() or 'aux' in k or 'future_head' in k for k in self.net.state_dict())
        for mot in (self.net.student, self.net.parent.mot):
            assert [b[1] for b in mot.virtual_schedule()]==PHYS
        self.set_route(route)

    def set_route(self, route):
        plan = plan_for(route)
        self.route, self.k, self.n = route, plan['K'], plan['N']

    @torch.inference_mode()
    def prefill(self, args, events=None, features=False):
        """One observation only. Do not retain across planning requests."""
        images, state, ctx, mask, z = args
        assert images.shape == (len(z), 3, 224, 448) and state.shape == (len(z), 8)
        assert z.shape == (len(state), 8, 7)
        net, parent = self.net, self.net.parent
        taps = {}
        if events is not None:
            events[0].record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            latents = parent.encode_image(images)
            if events is not None:
                events[1].record()
            context, cm = parent._append_proprio_to_context(ctx, mask, self.state.forward(state))
            video = parent.video_expert.prepare(
                x=latents, timestep=latents.new_zeros(len(latents)), context=context,
                context_mask=cm, action=None, fuse_vae_embedding_in_latents=True)
            length = video[0].shape[1]
            att = parent._build_mot_attention_mask(length, 8, video[9], latents.device)
            if features:
                keys, values = _video_with_taps(parent.mot, video, att[:length,:length], taps)
                taps.update(text=ctx, text_mask=mask, proprio=self.state.forward(state))
            else:
                keys, values = parent.mot.prefill_video_cache_tensor(
                    video[0], video[5], video[2], video[3], video[4], att[:length, :length])
            assert len(keys) == len(values) == 30
            emb = net.student_action.text_embedding(context)
            cond = (emb, cm[:, None, :].expand(-1, 8, -1), elastic.cache_text_kv(net.student_action, emb))
            if events is not None:
                events[2].record()
        return Frame(z, cond, (keys, values, att[length:, :]), taps)

    def _steps(self, frame, plan, prefix=None, trace=None, details=None):
        z, cond, cache, _ = frame
        n = plan['N']
        times, deltas = self.net.parent.infer_action_scheduler.build_inference_schedule(
            n, z.device, z.dtype, shift_override=1.0)
        key = (n,)
        for j, slots in enumerate(plan['steps_slots']):
            if prefix is not None:
                key = key + (tuple(slots),)
                if key in prefix:
                    z = prefix[key]
                    continue
            tau = (times[j]/1000).expand(len(z))
            v = velocity(self.net, z, tau, cond, cache, slots=slots, d=plan['d'],
                         native_timestep=times[j].expand(len(z)), trace=trace)
            z = z + v * deltas[j]
            if prefix is not None:
                prefix[key] = z
            if details is not None:
                details.append((times[j], deltas[j], v, z))
        return z

    @torch.inference_mode()
    def act(self, frame, route=None, events=None, normalized=False, details=None):
        plan = plan_for(route or self.route)
        self.calls = []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = self._steps(frame, plan, trace=self.calls, details=details)
            if events is not None:
                events[3].record()
        out = z if normalized else self.action.backward(z)
        if events is not None:
            events[4].record()
        return out

    @torch.inference_mode()
    def many(self, frame, routes):
        """Offline only. Prefix identity includes N and the entire preceding ordered slot lists."""
        prefix = {}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = {r:self._steps(frame, plan_for(r), prefix=prefix) for r in routes}
        self.prefix_evals = len(prefix)
        return result

    def plan(self, args, events=None):
        return self.act(self.prefill(args, events=events), events=events)

    @torch.inference_mode()
    def predict_many(self, inputs, keys):
        outputs = super().predict_many(inputs, keys)
        plan = plan_for(self.route)
        ids = sum(plan['steps_slots'], [])
        assert self.calls == [(i, PHYS[i]) for i in ids]
        for _, meta in outputs:
            meta.update(**plan, route=self.route, visual_slots=ids, physical_ids=[p for _,p in self.calls])
        return outputs


def pool(frame):
    taps = frame.features
    v4, v3 = taps['video_loop_4'].float(), taps['video_loop_3'].float()
    text, mask = taps['text'].float(), taps['text_mask']
    out = torch.cat([v4.mean(1), (v4-v3).mean(1),
                     (text*mask[...,None]).sum(1)/mask.sum(1,keepdim=True),
                     taps['proprio'].float()], dim=1)
    assert out.shape==(len(frame.z),7176)
    return out
