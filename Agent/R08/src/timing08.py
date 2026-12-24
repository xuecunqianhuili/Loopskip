"""Physical GPU 0, fixed resident tensors, 25 warmups and 100 CUDA Event timings."""
import os
import time
import torch
import numpy as np
from common import OUT, C, SEED, read, save, digest, OFFICIAL_STATS_SHA
from devices import require, occupancy, now
from inference import Resident, samples
from eval_cases import CASES, TIMINGS, spec
from evaluate import result_path


def distribution(data):
    return dict(
        mean=float(np.mean(data)),
        p50=float(np.median(data)),
        p95=float(np.percentile(data, 95)),
        max=float(np.max(data)),
    )


@torch.inference_mode()
def benchmark():
    physical = int(os.environ["R08_GPU"])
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
    assert physical == 0
    samples_cpu = samples()
    for initial in (TIMINGS[0], TIMINGS[2]):
        path = spec(initial)[0]
        policy = Resident(initial, *spec(initial))
        for case in TIMINGS:
            model, h, e, n = spec(case)
            if model != path:
                continue
            k = 4
            policy.n, policy.case = n, case
            assert (h, e) == (policy.action_horizon, policy.exec_prefix)
            for batch in (1, 4):
                inp = policy.inputs(*(x[:batch] for x in samples_cpu))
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
                    H=h, E=e, K=k,
                    N=n,
                )
                result[f"batch{batch}"][case] = data
                save(OUT / f"logs/timing_{batch}_{case}.json", times.tolist())
                print(case, batch, data, flush=True)
        del policy
        torch.cuda.empty_cache()
    result["weight_sha256"] = {case:digest(spec(case)[0]) for case in TIMINGS}
    result["normalization"] = OFFICIAL_STATS_SHA
    result["episode_estimates"] = {}
    from early08 import SUPPLEMENT
    for case in dict.fromkeys(CASES+(SUPPLEMENT,)):
        plan = read(OUT / f"plans/{case}.json")
        _, h, e, n = spec(case)
        timing_case = f"B0_32_10_N{n}" if h == 32 else f"H8_best_N{n}"
        counts = [(ep["steps"] + e - 1) // e for job in plan["jobs"]
                  for ep in read(result_path(case, job))["episodes"]]
        assert len(counts) == 2000
        mean_plans = sum(counts) / len(counts)
        result["episode_estimates"][case] = dict(
            mean_plans=mean_plans, total_plans=sum(counts), episodes=len(counts), timing_case=timing_case,
            mean_ms=mean_plans * result["batch1"][timing_case]["total_ms"]["mean"])
    save(OUT / "latency_benchmark.json", result)


if __name__ == "__main__":
    benchmark()
