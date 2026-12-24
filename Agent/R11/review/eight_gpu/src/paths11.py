"""Four fixed H8 paths. No global hooks, schedules, mutable KV cache or weight switching."""
from functools import partial
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from loopedwam.models import elastic
from inference import Resident as Original, DEFAULT_PROMPT

def _plan(k, n, skip=False):
    # K is the number of complete or partial action core traversals.
    slots = [0, 1, 2]
    for cycle in range(4 - k, 4):
        for index in range(6):
            if skip and cycle == 3 and index % 2 == 0:
                continue
            slots.append(3 + cycle * 6 + index)
    slots.extend((27, 28, 29))
    return dict(K=k, N=n, d=1/n, core=[6]*(k-1) + [3 if skip else 6], slots=slots)

PLANS = dict(S=_plan(4, 5), C=_plan(4, 2), A=_plan(2, 2), B=_plan(2, 2, True))


def velocity(net, z, tau, cond, cache, *, slots, d, native_timestep, trace=None, recompute=False):
    """Original elastic.velocity with explicit iteration over the retained virtual slots."""
    mot = net.student
    expert = net.student_action
    _, mask, text_kv = cond
    t = expert.time_embedding(elastic.sinusoidal_embedding_1d(expert.freq_dim, native_timestep))
    tmod = expert.time_projection(t).unflatten(1, (6, expert.hidden_dim))
    tmod = tmod + net.step_condition(tau.new_full(tau.shape, d))
    x = expert.action_encoder(z)
    freqs = expert.get_freqs(z.shape[1])
    schedule = mot.virtual_schedule()
    for slot in slots:
        physical = schedule[slot][1]
        if recompute and torch.is_grad_enabled():
            fn = partial(elastic._block, mot, physical, slot)
            x = checkpoint(fn, x, freqs, tmod, mask, *cache, text_kv, use_reentrant=False)
        else:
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
    def __init__(self, case, path, h=8, e=8, n=5, device="cuda:0", slots=None, noise_seed=42, route='S'):
        assert n in (5, PLANS[route]['N'])
        super().__init__(case, path, h, e, 5, device=device, slots=slots, noise_seed=noise_seed)
        self.set_route(route)

    def set_route(self, route):
        plan = PLANS[route]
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
                taps.update(text=ctx, text_mask=mask, proprio=context[:, -1:])
            else:
                keys, values = parent.mot.prefill_video_cache_tensor(
                    video[0], video[5], video[2], video[3], video[4], att[:length, :length])
            assert len(keys) == len(values) == 30
            emb = net.student_action.text_embedding(context)
            cond = (emb, cm[:, None, :].expand(-1, 8, -1), elastic.cache_text_kv(net.student_action, emb))
            if events is not None:
                events[2].record()
        return Frame(z, cond, (keys, values, att[length:, :]), taps)

    @torch.inference_mode()
    def act(self, frame, route=None, events=None):
        """Run one action path over a Frame. Euler updates leave the initial noise intact."""
        plan = PLANS[self.route if route is None else route]
        n = plan['N']
        z, cond, cache, _ = frame
        self.calls = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            times, deltas = self.net.parent.infer_action_scheduler.build_inference_schedule(
                n, z.device, z.dtype, shift_override=1.0)
            for j in range(n):
                tau = (times[j] / 1000).expand(len(z))
                v = velocity(self.net, z, tau, cond, cache, slots=plan['slots'], d=plan['d'],
                             native_timestep=times[j].expand(len(z)), trace=self.calls)
                z = z + v * deltas[j]
            if events is not None:
                events[3].record()
        physical = self.action.backward(z)
        if events is not None:
            events[4].record()
        return physical

    def plan(self, args, events=None):
        return self.act(self.prefill(args, events=events), events=events)

    @torch.inference_mode()
    def predict_many(self, inputs, keys):
        outputs = super().predict_many(inputs, keys)
        ids, physical = map(list, zip(*self.calls))
        plan = PLANS[self.route]
        assert ids == plan['slots'] * self.n
        for _, meta in outputs:
            meta.update(route=self.route, K=self.k, N=self.n, d=plan['d'], core=plan['core'],
                        action_blocks=len(ids), visual_slots=ids, physical_ids=physical)
        return outputs
