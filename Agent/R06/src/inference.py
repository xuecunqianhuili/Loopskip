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
from data06 import Frames
from loopedwam.models.elastic import load_elastic, SCHEDULES
from loopedwam.data.normalizer import load_normalizers, MODES
from devices import require, occupancy, now
from model06 import weight_path, load_model, base, C
from loopedwam.data.text import DEFAULT_PROMPT, TextCache
from loopedwam.models.donors import load_wan21_vae


def initial_noise(n, device):
    g = torch.Generator(device="cpu").manual_seed(SEED)
    return torch.randn((1, 32, 7), generator=g, dtype=torch.float32).to(device).expand(n, -1, -1).contiguous()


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
        else:
            self.net = load_model(self.name,self.device,verify=False)
            self.vae = load_wan21_vae(VAE, device=self.device, dtype=torch.float32)
        assert digest(STATS)==OFFICIAL_STATS_SHA
        norms=load_normalizers(STATS,"min/max")
        for norm in norms.values():
            norm.offset = norm.offset.to(self.device)
            norm.scale = norm.scale.to(self.device)
        self.action,self.state=norms["action"], norms["state"]
        self.twin=Resident("B0_N5",device) if case=="Step0" else None
        assert all(p.dtype == torch.float32 for m in (self.net, self.vae) for p in m.parameters())
        self.text = TextCache(DATA / "text")
        self.select(case)

    def select(self, case):
        name, k, n = TIMING_CASES[case]
        assert name == self.name
        if self.official:
            assert k == 4 and list(SCHEDULES[f"flat_k4_n{n}"]) == [4] * n
        else:
            assert k in (1, 2) and (k==1 or self.net.loop is not None)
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
                    dict(latents=latents, proprio=self.state.forward(state), context=ctx, mask=mask),self.k
                )
                mark(2)
                result = self.net.rollout(z, cond, self.k, self.n)
            mark(3)
        physical = self.action.backward(result)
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
        if self.twin is not None and self.crosscheck:
            from adapter.eval_libero import to_libero_actions
            truth=self.twin.plan(args).cpu().numpy()
            for e,x,y in zip(traces,physical,truth,strict=True):
                gap=np.abs(to_libero_actions(x)-to_libero_actions(y))
                e.update(first=float(gap[0].max()),ten=float(gap[:10].max()),pre_sign=float(np.abs(x-y)[:10].max()))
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
    physical = int(os.environ["R06_GPU"])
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
    assert physical==0
    for name, initial in [(OFFICIAL,"B0_N5"),(base(),"P1_N5"),("P2","P2_N5")]:
        policy=Resident(initial)
        for case in ("B0_N2","B0_N5","P1_N2","P1_N5","P1_N6","P2_N2","P2_N4","P2_N5"):
            model,k,n=TIMING_CASES[case]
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
    result["weight_sha256"]={n:digest(weight_path(n)) for n in (OFFICIAL,base(),"P2")}
    result["normalization"]=OFFICIAL_STATS_SHA
    save(OUT/"latency_benchmark.json",result)

if __name__=="__main__": benchmark()
