"""Vectorized fixed-noise inference for independent harness sessions."""
from collections import defaultdict
from functools import partial
from .compensation import Correction
from time import perf_counter

import numpy as np
import torch

from .model import ACTION_GEAR_DEPTHS, ACTION_GEAR_SLOTS, FAST_COMPATIBLE_GEARS
from .policy import DEFAULT_PROMPT
from .router import ALLOWED_FAMILIES, wam_joint_features, wam_state_features, wam_video_gate_features
from .stage2 import choose_oracle_gears, compute_wam_gear_errors


def groups(labels):
    by_label = defaultdict(list)
    for i, label in enumerate(labels):
        by_label[label].append(i)
    return by_label.items()


def dispatch(model, x, tmod, cond, cache, gears, token_hook=None):
    """Gather only the cache slots needed by each gear, then restore session order."""
    if len(set(gears)) == 1:
        hook = partial(token_hook, list(range(len(x))), gears[0]) if token_hook else None
        return model.forward_gear_tail(x, tmod, cond, cache, gear=gears[0], token_hook=hook)
    keys, values, attn = cache
    _, mask, text = cond
    result = None
    for gear, ids in groups(gears):
        index = torch.tensor(ids, device=x.device)
        slots = ACTION_GEAR_SLOTS[gear][1:]
        subset = [[t.index_select(0, index) if s in slots else None for s, t in enumerate(seq)]
                  for seq in (keys, values)]
        text_subset = [(k.index_select(0, index), v.index_select(0, index)) for k, v in text]
        velocity = model.forward_gear_tail(
            x.index_select(0, index), tmod.index_select(0, index),
            (None, mask.index_select(0, index), text_subset), (*subset, attn), gear=gear,
            token_hook=partial(token_hook, ids, gear) if token_hook else None,
        )
        if result is None:
            result = velocity.new_empty((len(x), *velocity.shape[1:]))
        result.index_copy_(0, index, velocity)
    return result


def video_modes(policy, latents, states, contact):
    b = len(states)
    if policy.mode == "oracle" or (policy.mode.isdigit() and int(policy.mode) not in FAST_COMPATIBLE_GEARS):
        return ["full30"] * b, False
    if policy.video_mode != "auto":
        return [policy.video_mode] * b, False
    if policy.model.enable_fast_video:
        if policy.mode.isdigit():
            return ["fast12"] * b, False
        if policy.video_gate is not None:
            feat = wam_video_gate_features(latents, states, contact)
            fast = policy.video_gate.should_use_fast12(feat, policy.video_threshold)
            return ["fast12" if use else "full30" for use in fast.tolist()], True
    return ["full30"] * b, False


def denoise(policy, sample, contact, z, mode, capture=None):
    correction = Correction(getattr(policy, "adapter", None), mode, len(z))
    model, b = policy.model, len(z)
    t0 = perf_counter()
    context, mask, keys, values, attn = model.prefill(sample, video_mode=mode)
    cache = (keys, values, attn)
    cond = model.conditioning(model.student_action, context, mask)
    prefill_ms = (perf_counter() - t0) * 1000
    states = sample["proprio"][:, 0]
    times, deltas = model.parent.infer_action_scheduler.build_inference_schedule(
        policy.steps, z.device, z.dtype, shift_override=1.0
    )
    depth_log = [[] for _ in range(b)]
    router_ms = 0.
    fixed = None
    d = 1. / policy.steps

    def route(features, tau):
        return policy.router.select_gear(
            features, tau, decision_mode=policy.decision_mode, epsilon=policy.epsilon,
            cost_lambda=policy.cost_lambda, restrict_fast_video=(mode == "fast12"),
        ).tolist()

    if policy.mode.isdigit():
        fixed = [int(policy.mode)] * b
    elif policy.mode == "router" and policy.router.family == "state":
        t0 = perf_counter()
        fixed = route(wam_state_features(values[0], states, contact), None)
        router_ms += (perf_counter() - t0) * 1000
    action_ms = 0.
    for native, delta in zip(times, deltas):
        tau = (native / 1000.).expand(b)
        t0 = perf_counter()
        tmod = model.base_tmod(tau, d=d, video_mode=mode, native_timestep=native.expand(b))
        x = model.forward_prelude_slot0(z, tmod, cond, cache)
        if policy.mode == "oracle":
            allowed = ALLOWED_FAMILIES[policy.oracle_family]
            preds = {g: model.forward_gear_tail(x, tmod, cond, cache, gear=g) for g in set(allowed) | {6}}
            pad = torch.zeros(z.shape[:2], device=z.device, dtype=torch.bool)
            errs = compute_wam_gear_errors(
                {g: preds.get(g, preds[6]) for g in range(7)}, preds[6], pad,
                exec_prefix=policy.exec_prefix, gripper_weight=policy.gripper_weight,
            )
            choices = torch.tensor(allowed, device=z.device)
            chosen, _ = choose_oracle_gears(errs, tau, contact, choices, epsilon=policy.epsilon,
                                            contact_weight=policy.contact_weight)
            gears = choices[chosen].tolist()
            vel = torch.stack([preds[g][i] for i, g in enumerate(gears)])
        else:
            gears = fixed
            if gears is None:
                action_ms += (perf_counter() - t0) * 1000
                t0 = perf_counter()
                feat = wam_joint_features(x, values[0], states, tau, tau.new_full((b,), d), contact,
                                          exec_prefix=policy.exec_prefix)
                gears = route(feat, tau)
                router_ms += (perf_counter() - t0) * 1000
                t0 = perf_counter()
            hook = None
            if len(depth_log[0]) == 1:
                if capture is not None:
                    assert correction.adapter is None
                    hook = capture
                else:
                    hook = correction.bind([g[0] for g in depth_log])
            vel = dispatch(model, x, tmod, cond, cache, gears, hook)
            if capture is not None and hook is not None:
                capture.reference(model, x, tmod, cond, cache, gears, z, vel, delta)
        z = z + vel * delta
        action_ms += (perf_counter() - t0) * 1000
        for i, g in enumerate(gears):
            depth_log[i].append(g)
    return z, depth_log, prefill_ms, action_ms, router_ms, correction


@torch.inference_mode()
def predict_many(policy, inputs, official=False):
    """Predict a batch of (image, state, task, delta) with identical per-query seed."""
    if not official and not policy.fixed_noise:
        raise ValueError("Rolling-noise policies require a single harness session")
    start = perf_counter()
    images, states, instructions, deltas = zip(*inputs)
    b = len(inputs)
    states = policy.normalizer["state"].forward(torch.as_tensor(np.asarray(states, dtype=np.float32)))
    text = [policy.text(DEFAULT_PROMPT.format(task=name)) for name in instructions]
    parent = policy.model if official and not policy.elastic else policy.model.parent
    device = parent.device
    horizon = 32 if official else policy.action_horizon
    # The single-session policy re-seeds the CPU generator on every replan.
    gen = torch.Generator(device="cpu").manual_seed(policy.seed)
    noise = torch.randn((1, horizon, policy.action_dim), generator=gen, dtype=torch.float32)
    z = noise.to(device).expand(b, -1, -1).contiguous()
    context = torch.stack([c.squeeze(0) for c, _ in text]).to(device, torch.float32)
    mask = torch.stack([m.reshape(-1) for _, m in text]).to(device, torch.bool)
    states = states.reshape(b, -1).to(device, torch.float32)
    contact = torch.tensor(deltas, device=device, dtype=torch.float32)
    t0 = perf_counter()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        latents = parent.encode_image(torch.stack(images).to(device, torch.float32))
        vae_ms = (perf_counter() - t0) * 1000
        sample = dict(first_frame_latents=latents, proprio=states[:, None], context=context, context_mask=mask)
        if official:
            if not policy.elastic:
                raise ValueError("The original teacher uses the upstream single-session implementation")
            from loopedwam.models.elastic import SCHEDULES
            schedule = SCHEDULES[f"flat_k{policy.action_loops}_n{policy.steps}"]
            result = policy.model.rollout(sample, schedule, z)
            logs = [{} for _ in inputs]
        else:
            t0 = perf_counter()
            modes, gated = video_modes(policy, latents, states, contact)
            gate_ms = (perf_counter() - t0) * 1000
            result, logs = torch.empty_like(z), [None] * b
            for mode, ids in groups(modes):
                if len(ids) == b:
                    part, contacts, initial = sample, contact, z
                else:
                    ix = torch.tensor(ids, device=device)
                    part = {k: t.index_select(0, ix) for k, t in sample.items()}
                    contacts, initial = contact.index_select(0, ix), z.index_select(0, ix)
                out, history, prefill, action, routing, correction = denoise(policy, part, contacts, initial, mode)
                for row, i in enumerate(ids):
                    result[i] = out[row]
                    gears = history[row]
                    depths = [ACTION_GEAR_DEPTHS[g] for g in gears]
                    logs[i] = dict(video_mode=mode, video_gate_used=gated, video_depth=12 if mode == "fast12" else 30,
                                   action_gears=gears, action_depths=depths, correction=correction.rows[row], mean_action_depth=float(np.mean(depths)),
                                   total_action_blocks=sum(depths), vae_ms=round(vae_ms, 3),
                                   video_prefill_ms=round(prefill, 3), router_ms=round(gate_ms + routing, 3),
                                   action_denoise_ms=round(action, 3))
    actions = policy.normalizer["action"].backward(result.float().cpu()).numpy()
    elapsed = round(1000 * (perf_counter() - start), 3)
    for row in logs:
        if "correction" in row:
            row["correction"] = Correction.stats(row["correction"])
        row.update(total_ms=elapsed, inference_batch=b)
    return list(zip(actions, logs))
