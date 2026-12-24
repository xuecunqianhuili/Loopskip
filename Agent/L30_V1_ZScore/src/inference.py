"""One fixed (model, K, N) per resident. No persistent action or noise state in the policy."""

import os
import time
import numpy as np
import torch
from common import OUT, CASES, STATS, DATA, SEED, VAE, STEPS, read, save, digest
from common import (
    TIMING_CASES,
    OFFICIAL,
    OFFICIAL_MODEL,
    OFFICIAL_STATS,
    OFFICIAL_SHA,
    OFFICIAL_STATS_SHA,
    action_blocks,
)
from data30 import Norm, Frames
from loopedwam.models.elastic import load_elastic, SCHEDULES
from loopedwam.data.normalizer import load_normalizers, MODES
from devices import require, occupancy, now
from model30 import FM, load_model
from loopedwam.data.text import DEFAULT_PROMPT, TextCache
from loopedwam.models.donors import load_wan21_vae


def initial_noise(n, device):
    g = torch.Generator(device="cpu").manual_seed(SEED)
    return torch.randn((1, 32, 7), generator=g, dtype=torch.float32).to(device).expand(n, -1, -1).contiguous()


def weight_path(name):
    if name == OFFICIAL:
        assert digest(OFFICIAL_MODEL) == OFFICIAL_SHA and digest(OFFICIAL_STATS) == OFFICIAL_STATS_SHA
        return OFFICIAL_MODEL
    assert name == "M1"
    d = read(OUT / f"training/{name}/done.json")
    assert d["name"] == name and d["step"] == STEPS
    p = OUT / f"training/{name}/ema.pt"
    assert str(p) == d["ema_path"] and digest(p) == d["ema_sha256"]
    return p


def rollout(net, z, cond, k, n):
    times, deltas = FM.build_inference_schedule(n, z.device, z.dtype)
    for t, dt in zip(times, deltas):
        z = FM.step(net.velocity(z, t.expand(len(z)), cond, k), dt, z)
    return z


class Resident:
    exec_prefix = 10
    action_horizon = 32
    seed = SEED

    def __init__(self, case, device="cuda:0"):
        self.device = torch.device(device)
        self.name, k, n = TIMING_CASES[case]
        path = weight_path(self.name)
        self.official = self.name == OFFICIAL
        if self.official:
            # Load on CPU so the upstream CUDA shortcut does not downcast VAE weights.
            net, payload = load_elastic(path, VAE, device="cpu")
            assert "student_action" in payload and "step_condition" in payload
            del payload
            self.net = net.eval().requires_grad_(False).to(self.device)
            self.vae = self.net.parent.vae
            assert MODES["libero"] == "min/max" and self.net.parent.action_dim == 7
            norms = load_normalizers(OFFICIAL_STATS, MODES["libero"])
            for norm in norms.values():
                norm.offset = norm.offset.to(self.device)
                norm.scale = norm.scale.to(self.device)
            self.action, self.state = norms["action"], norms["state"]
        else:
            self.net = load_model(self.name, self.device, path).eval().requires_grad_(False)
            self.vae = load_wan21_vae(VAE, device=self.device, dtype=torch.float32)
            stats = read(STATS)
            self.action = Norm(stats["action"], self.device)
            self.state = Norm(stats["state"], self.device)
        assert all(p.dtype == torch.float32 for m in (self.net, self.vae) for p in m.parameters())
        self.text = TextCache(DATA / "text")
        self.select(case)

    def select(self, case):
        name, k, n = TIMING_CASES[case]
        assert name == self.name
        if self.official:
            assert k == 4 and list(SCHEDULES[f"flat_k4_n{n}"]) == [4] * n
        else:
            assert k in (1, 2) and self.net.loop is not None
        self.case, self.k, self.n = case, k, n

    def official_steps(self, z, state, ctx, mask, latents, mark):
        # Use the official rollout equation and insert the visual/denoising event boundary.
        net = self.net
        sample = dict(
            first_frame_latents=latents,
            proprio=self.state.forward(state)[:, None],
            context=ctx,
            context_mask=mask,
        )
        context, cm, keys, values, attention = net.prefill(sample)
        cond = net.conditioning(net.student_action, context, cm)
        mark(2)
        times, deltas = net.parent.infer_action_scheduler.build_inference_schedule(
            self.n, z.device, z.dtype, shift_override=1.0
        )
        for j, k in enumerate(SCHEDULES[f"flat_k4_n{self.n}"]):
            tau = (times[j] / 1000).expand(len(z))
            v = net.velocity(
                z,
                tau,
                cond,
                (keys, values, attention),
                loops=k,
                d=1 / self.n,
                native_timestep=times[j].expand(len(z)),
            )
            z = z + v * deltas[j]
        return z

    def inputs(self, images, states, prompts):
        ctx, mask = zip(*(self.text(p) for p in prompts))
        return (
            images.to(self.device, dtype=torch.float32),
            states.to(self.device, dtype=torch.float32),
            torch.stack(ctx).to(self.device, dtype=torch.float32),
            torch.stack(mask).to(self.device),
            initial_noise(len(images), self.device),
        )

    @torch.inference_mode()
    def plan(self, args, events=None):
        images, state, ctx, mask, z = args

        def mark(i):
            if events is not None:
                events[i].record()

        mark(0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            latents = self.vae.model.encode(images.unsqueeze(2), self.vae.scale).float()
            self.vae.model.clear_cache()
            mark(1)
            if self.official:
                result = self.official_steps(z, state, ctx, mask, latents, mark)
            else:
                cond = self.net.prefill(
                    dict(latents=latents, proprio=self.state.encode(state), context=ctx, mask=mask)
                )
                mark(2)
                result = rollout(self.net, z, cond, self.k, self.n)
            mark(3)
        physical = self.action.backward(result) if self.official else self.action.decode(result)
        mark(4)
        return physical

    @torch.inference_mode()
    def predict_many(self, inputs):
        assert 1 <= len(inputs) <= 4
        images, states, task_names, _ = zip(*inputs)
        args = self.inputs(
            torch.stack(images),
            torch.as_tensor(np.asarray(states, dtype=np.float32)),
            [DEFAULT_PROMPT.format(task=s) for s in task_names],
        )
        physical = self.plan(args).cpu().numpy()
        assert np.isfinite(physical).all()
        traces = [
            dict(
                case=self.case,
                K=self.k,
                N=self.n,
                inference_batch=len(inputs),
                video_depth=30,
                action_blocks=action_blocks(self.case),
                continuous_outside_unit=int((np.abs(x[:10, :6]) > 1).sum()),
            )
            for x in physical
        ]
        return list(zip(physical, traces))


def distribution(data):
    return dict(
        mean=float(np.mean(data)),
        p50=float(np.median(data)),
        p95=float(np.percentile(data, 95)),
        max=float(np.max(data)),
    )


@torch.inference_mode()
def benchmark():
    physical = int(os.environ["L30_GPU"])
    require(physical)
    result = dict(
        protocol=dict(
            warmup=25,
            iterations=100,
            timer="CUDA events",
            cuda_graph=False,
            weights="fp32",
            amp="bf16",
            device=torch.cuda.get_device_name(),
            uuid=os.environ["CUDA_VISIBLE_DEVICES"],
            units="ms",
            boundaries="device-resident images, cached text and initial noise to physical action tensor, excluding host I/O and environment",
            images=read(OUT / "checks/bench_images.json"),
            seed=SEED,
        ),
        batch1={},
        batch4={},
    )
    prompts = read(DATA / "prompts.json")
    frames = Frames()
    input_path = OUT / "checks/bench_images.pt"
    assert digest(input_path) == result["protocol"]["images"]["sha256"]
    images = torch.load(input_path, weights_only=True, map_location="cpu")
    for name in (OFFICIAL, "M1"):
        policy = Resident("B0_N5" if name == OFFICIAL else "E1a")
        for case, (model, k, n) in TIMING_CASES.items():
            if model != name:
                continue
            policy.select(case)
            for batch in (1, 4):
                inp = policy.inputs(
                    images[:batch],
                    frames.states[:batch],
                    [prompts[i] for i in frames.labels[:batch].tolist()],
                )
                for _ in range(25):
                    pred = policy.plan(inp)
                assert torch.isfinite(pred).all()
                torch.cuda.synchronize()
                baseline = occupancy(physical)
                tstart = now()
                torch.cuda.reset_peak_memory_stats()
                stamps = [[torch.cuda.Event(enable_timing=True) for _ in range(5)] for i in range(100)]
                start = time.monotonic()
                for events in stamps:
                    pred = policy.plan(inp, events)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - start
                assert torch.isfinite(pred).all()
                times = np.array(
                    [
                        [r[i].elapsed_time(r[j]) for i, j in ((0, 1), (1, 2), (0, 2), (2, 3), (0, 4))]
                        for r in stamps
                    ]
                )
                data = {
                    f"{key}_ms": distribution(values)
                    for key, values in zip(("vae", "prefill", "vis", "act", "total"), times.T)
                }
                data.update(
                    begin_utc=tstart,
                    end_utc=now(),
                    before=baseline,
                    after=occupancy(physical),
                    resident_pid=os.getpid(),
                    peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    requests_per_s=batch * 100 / elapsed,
                    act_per_step_ms=distribution(times[:, 3] / n),
                    wall_seconds=elapsed,
                    K=k,
                    N=n,
                )
                result[f"batch{batch}"][case] = data
                save(OUT / f"logs/timing_{batch}_{case}.json", times.tolist())
                print(case, batch, data, flush=True)
        del policy
        torch.cuda.empty_cache()
    result["weight_sha256"] = {
        OFFICIAL: OFFICIAL_SHA,
        "M1": read(OUT / "training/M1/done.json")["ema_sha256"],
    }
    result["normalization"] = {
        OFFICIAL: dict(mode="official min/max", file_sha256=OFFICIAL_STATS_SHA),
        "M1": dict(mode="z-score, binary grip", file_sha256=digest(STATS)),
    }
    result.update(select_evaluations(result["batch1"]))
    save(OUT / "latency_benchmark.json", result)


def select_evaluations(batch1):
    assert set(batch1) == set(TIMING_CASES)
    ms = {k: v["total_ms"]["mean"] for k, v in batch1.items()}
    n6 = abs(ms["E1b"] - ms["E1d_N6"]) < abs(ms["E1b"] - ms["E1d"])
    return dict(
        closest_k1="E1d_N6" if n6 else "E1d",
        eval_cases=[k for k in CASES if n6 or k != "E1d_N6"],
        run_n6=n6,
        selection_metric="absolute difference to E1b by batch-1 mean total CUDA ms, ties choose N7",
    )


if __name__ == "__main__":
    benchmark()
