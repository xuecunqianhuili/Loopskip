"""Shared serving, gate and timing path. No global horizon override."""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

from common import OUT, STATS, DATA, SEED, VAE, read, save, digest, OFFICIAL_STATS_SHA
from devices import require
from loopedwam.models.elastic import load_elastic, SCHEDULES, cache_text_kv
from loopedwam.data.normalizer import load_normalizers, MODES
from loopedwam.data.text import DEFAULT_PROMPT, TextCache


def initial_noise(n, device, h):
    g = torch.Generator(device="cpu").manual_seed(SEED)
    noise = torch.randn((1, h, 7), generator=g, dtype=torch.float32)
    return noise.to(device).expand(n, -1, -1).contiguous()


class Resident:
    seed = SEED
    k = 4

    def __init__(self, case, path, h, e, n, device="cuda:0", slots=None):
        assert (h, e) in [(8, 8), (32, 10), (32, 8)] and n in (2, 5)
        assert os.environ["WAM_EVAL_GRAPHS"] == "0"
        self.device = torch.device(device)
        self.case, self.action_horizon, self.exec_prefix, self.n = case, h, e, n
        self.slots = slots or {}
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # CPU loading keeps VAE weights FP32 just like all other modules.
        net, payload = load_elastic(path, VAE, device="cpu")
        if h == 8:
            if payload.get("stats_sha256") != OFFICIAL_STATS_SHA or payload.get("horizon") != h:
                raise ValueError("wrong EMA stats_sha256 or horizon")
        del payload
        self.net = net.eval().requires_grad_(False).to(self.device)
        self.vae = self.net.parent.vae
        assert len(net.student_action.blocks) == len(net.parent.video_expert.blocks) == 12
        assert len(net.student.virtual_schedule()) == 30
        assert MODES["libero"] == "min/max" and net.parent.action_dim == 7
        assert digest(STATS) == OFFICIAL_STATS_SHA
        norms = load_normalizers(STATS, "min/max")
        for norm in norms.values():
            norm.offset = norm.offset.to(self.device)
            norm.scale = norm.scale.to(self.device)
        self.action, self.state = norms["action"], norms["state"]
        assert all(p.dtype == torch.float32 for p in self.net.parameters())
        self.text = TextCache(DATA / "text")
        self.pad_prompt = read(DATA / "prompts.json")[-1]
        self.pad_image = torch.zeros((3, 224, 448))
        self.pad_state = np.zeros(net.parent.proprio_dim, np.float32)

    def steps(self, z, state, ctx, mask, latents, mark):
        # As in LoopedWAME.prefill/conditioning, with explicit H in both masks.
        net, h = self.net, self.action_horizon
        parent = net.parent
        context, cm = parent._append_proprio_to_context(ctx, mask, self.state.forward(state))
        video = parent.video_expert.prepare(
            x=latents, timestep=latents.new_zeros(len(latents)), context=context,
            context_mask=cm, action=None, fuse_vae_embedding_in_latents=True)
        length = video[0].shape[1]
        att = parent._build_mot_attention_mask(length, h, video[9], latents.device)
        keys, values = parent.mot.prefill_video_cache_tensor(
            video[0], video[5], video[2], video[3], video[4], att[:length, :length])
        emb = net.student_action.text_embedding(context)
        cond = (emb, cm[:, None, :].expand(-1, h, -1), cache_text_kv(net.student_action, emb))
        mark(2)
        times, deltas = parent.infer_action_scheduler.build_inference_schedule(
            self.n, z.device, z.dtype, shift_override=1.0)
        assert z.shape == (len(state), h, 7)
        for j, k in enumerate(SCHEDULES[f"flat_k4_n{self.n}"]):
            assert k == 4
            tau = (times[j] / 1000).expand(len(z))
            v = net.velocity(z, tau, cond, (keys, values, att[length:, :]), loops=k,
                             d=1 / self.n, native_timestep=times[j].expand(len(z)))
            z = z + v * deltas[j]
        return z

    def inputs(self, images, states, prompts):
        ctx, mask = zip(*(self.text(p) for p in prompts))
        return (images.to(self.device, dtype=torch.float32), states.to(self.device, dtype=torch.float32),
                torch.stack(ctx).to(self.device, dtype=torch.float32), torch.stack(mask).to(self.device),
                initial_noise(len(images), self.device, self.action_horizon))

    @torch.inference_mode()
    def plan(self, args, events=None):
        images, state, ctx, mask, z = args
        def mark(i):
            if events is not None:
                events[i].record()
        mark(0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            latents = self.net.parent.encode_image(images)
            mark(1)
            result = self.steps(z, state, ctx, mask, latents, mark)
            mark(3)
        physical = self.action.backward(result)
        mark(4)
        return physical

    @torch.inference_mode()
    def predict_many(self, inputs, keys):
        assert 1 <= len(inputs) == len(keys) <= 4
        active = [self.slots[(s, t)] for s, t, _ in keys]
        assert len(set(active)) == len(inputs) and set(active) <= set(range(4))
        images, states, prompts = [self.pad_image]*4, [self.pad_state]*4, [self.pad_prompt]*4
        for (image, state, task, _), slot in zip(inputs, active, strict=True):
            images[slot], states[slot], prompts[slot] = image, state, DEFAULT_PROMPT.format(task=task)
        # stack materializes independent rows, including the placeholders.
        args = self.inputs(torch.stack(images), torch.as_tensor(np.stack(states)), prompts)
        physical = self.plan(args).cpu().numpy()
        assert physical.shape == (4, self.action_horizon, 7) and np.isfinite(physical).all()
        return [(physical[i], dict(case=self.case, K=4, H=self.action_horizon, E=self.exec_prefix,
                                   N=self.n, inference_batch=4, slot=i, active_slots=sorted(active),
                                   video_depth=30, action_blocks=30*self.n,
                                   continuous_outside_unit=int((np.abs(physical[i, :self.exec_prefix, :6]) > 1).sum())))
                for i in active]


def samples():
    path = OUT / "checks/bench_images.pt"
    assert digest(path) == read(path.with_suffix(".json"))["sha256"]
    images = torch.load(path, weights_only=True, map_location="cpu")
    prompts = read(DATA / "prompts.json")
    with np.load(DATA / "windows.npz") as arr:
        return images, torch.from_numpy(arr["states"][:4]), [prompts[i] for i in arr["prompt_id"][:4]]


def isolation(policy):
    # Compare exact float32 bits with realistic neighbours vs. independent placeholders.
    from adapter.eval_libero import to_libero_actions
    images, states, prompts = samples()
    start, end = DEFAULT_PROMPT.split("{task}")
    inputs = [(i, s.numpy(), p[len(start):len(p)-len(end)], 0.) for i,s,p in zip(images, states, prompts)]
    keys = [("check", i, 0) for i in range(4)]
    old = policy.slots
    try:
        policy.slots = {k[:2]: i for i,k in enumerate(keys)}
        full = policy.predict_many(inputs, keys)
        equal = []
        for i in range(4):
            one = policy.predict_many([inputs[i]], [keys[i]])[0][0]
            assert to_libero_actions(one).shape == (policy.action_horizon, 7)
            equal.append(one.tobytes() == full[i][0].tobytes())
        assert all(equal), equal
        return dict(identical=equal, shape=[4, policy.action_horizon, 7],
                    sha256=hashlib.sha256(np.stack([x for x,_ in full]).tobytes()).hexdigest())
    finally:
        policy.slots = old


def gate1(path):
    assert int(os.environ["R08_GPU"]) == 0
    require(0)
    policy = Resident("Gate1", path, 8, 8, 5)
    stats = {}
    for n in (5, 2):
        policy.n = n
        stats[f"N{n}"] = isolation(policy)
    save(path.parent / "forward.json", dict(status="PASS", sha256=digest(path), observations=stats,
        stats_sha256=OFFICIAL_STATS_SHA, horizon=8, weights="fp32", amp="bf16", batch=4))


if __name__ == "__main__":
    if sys.argv[1:] == ["latency"]:
        from timing08 import benchmark
        benchmark()
    elif sys.argv[1] == "gate1":
        gate1(Path(sys.argv[2]))
    else:
        raise SystemExit("expected latency or gate1 FILE")
