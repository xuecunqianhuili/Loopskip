"""Shape-stable per-query CUDA graphs, including dynamic routing between segments."""
from time import perf_counter

import numpy as np
import torch

from .batched import video_modes
from .model import ACTION_GEAR_DEPTHS
from .policy import DEFAULT_PROMPT
from .router import wam_joint_features, wam_state_features


class QueryGraphs:
    """Replay only the requested action tail, with exactly one row per policy call.

    One instance is owned by a serialized harness prediction server. Each captured
    segment writes distinct buffers. Dependent segments always read the same
    addresses, and each observation supplies new image, state, text and noise.
    """

    def __init__(self, policy):
        self.policy = policy
        self.stream = torch.cuda.Stream(device=policy.device)
        self.graphs = {}
        self.buffers = {}

    def _input(self, name, tensor):
        if name not in self.buffers:
            self.buffers[name] = torch.empty_like(tensor, device=self.policy.device)
        buf = self.buffers[name]
        if tensor.shape != buf.shape or tensor.dtype != buf.dtype:
            raise ValueError(f"Changed inference input signature for {name}")
        buf.copy_(tensor, non_blocking=True)
        return buf

    def _replay(self, name, fn):
        if name not in self.graphs:
            cur = torch.cuda.current_stream()
            self.stream.wait_stream(cur)
            with torch.cuda.stream(self.stream):
                for _ in range(2):
                    fn()
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    result = fn()
                finally:
                    graph.capture_end()
                self.graphs[name] = graph, result
            cur.wait_stream(self.stream)
        graph, result = self.graphs[name]
        graph.replay()
        return result

    @torch.inference_mode()
    def predict(self, image, raw_state, instruction, contact_delta):
        p = self.policy
        model = p.model
        context, mask = p.text(DEFAULT_PROMPT.format(task=instruction))
        state = p.normalizer["state"].forward(torch.as_tensor(np.asarray(raw_state, dtype=np.float32)))
        generator = torch.Generator(device="cpu").manual_seed(p.seed) if p.fixed_noise else p._rolling_gen
        noise = torch.randn((1, p.action_horizon, p.action_dim), generator=generator, dtype=torch.float32)
        start = perf_counter()
        img = self._input("image", image.unsqueeze(0).float())
        state = self._input("state", state.reshape(1, -1).float())
        contact = self._input("contact", torch.tensor([contact_delta], dtype=torch.float32))
        ctx = self._input("context", context.reshape(1, *context.shape[-2:]).float())
        mask = self._input("mask", mask.reshape(1, -1).bool())
        z = self._input("z", noise)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            latent = self._replay("vae", lambda: model.parent.encode_image(img))
            vae_ms = (perf_counter() - start) * 1000
            t0 = perf_counter()
            (mode,), gated = video_modes(p, latent, state, contact)
            router_ms = (perf_counter() - t0) * 1000

            def prefill():
                sample = dict(first_frame_latents=latent, context=ctx, context_mask=mask, proprio=state[:, None])
                c, m, k, v, a = model.prefill(sample, video_mode=mode)
                return model.conditioning(model.student_action, c, m), (k, v, a)

            t0 = perf_counter()
            cond, cache = self._replay(("prefill", mode), prefill)
            prefill_ms = (perf_counter() - t0) * 1000
            times, deltas = model.parent.infer_action_scheduler.build_inference_schedule(
                p.steps, p.device, z.dtype, shift_override=1.)
            d = 1. / p.steps

            def choose(feat, tau):
                return int(p.router.select_gear(feat, tau, decision_mode=p.decision_mode, epsilon=p.epsilon,
                                                cost_lambda=p.cost_lambda, restrict_fast_video=mode == "fast12").item())

            fixed = None
            if p.mode.isdigit():
                fixed = int(p.mode)
            elif p.router.family == "state":
                t0 = perf_counter()
                fixed = choose(wam_state_features(cache[1][0], state, contact), None)
                router_ms += (perf_counter() - t0) * 1000
            gears, action_ms = [], 0.
            for time_step, delta in zip(times, deltas):
                t0 = perf_counter()
                native = self._input("native", time_step.expand(1))
                tau = self._input("tau", (time_step / 1000.).expand(1))

                def prelude():
                    tm = model.base_tmod(tau, d=d, video_mode=mode, native_timestep=native)
                    return tm, model.forward_prelude_slot0(z, tm, cond, cache)

                tmod, x = self._replay(("prelude", mode), prelude)
                gear = fixed
                if gear is None:
                    action_ms += (perf_counter() - t0) * 1000
                    t0 = perf_counter()
                    feat = wam_joint_features(x, cache[1][0], state, tau, tau.new_full((1,), d), contact,
                                              exec_prefix=p.exec_prefix)
                    gear = choose(feat, tau)
                    router_ms += (perf_counter() - t0) * 1000
                    t0 = perf_counter()
                vel = self._replay(("tail", mode, gear),
                                   lambda: model.forward_gear_tail(x, tmod, cond, cache, gear=gear))
                z.copy_(z + vel * delta)
                gears.append(gear)
                action_ms += (perf_counter() - t0) * 1000
        denorm = p.normalizer["action"].backward(z.float().cpu())[0].numpy()
        depths = [ACTION_GEAR_DEPTHS[g] for g in gears]
        return denorm, dict(video_mode=mode, video_gate_used=gated, video_depth=12 if mode == "fast12" else 30,
                            action_gears=gears, action_depths=depths, mean_action_depth=float(np.mean(depths)),
                            total_action_blocks=sum(depths), vae_ms=round(vae_ms, 3), video_prefill_ms=round(prefill_ms, 3),
                            router_ms=round(router_ms, 3), action_denoise_ms=round(action_ms, 3),
                            total_ms=round(1000 * (perf_counter() - start), 3), inference_batch=1, cuda_graph=True)
