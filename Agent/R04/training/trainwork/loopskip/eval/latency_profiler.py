import argparse
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from loopskip.data.chunks import Chunks
from loopskip.models.elastic_dit import DEPTHS
from loopskip.policy import Policy
from loopskip.runtime import log


def example(data, index):
    sample = data[index]
    batch = {key: sample[key][None] for key in ("state", "images", "dims", "words", "contact") if key in sample}
    return data.transforms[sample["task"]], batch


def measure(args):
    policy = Policy(args.checkpoint, args.device, args.router, not args.fp32)
    device = policy.device
    data = Chunks(policy.metadata, args.root or policy.data["root"], policy.model.horizon, "valid")
    rng = np.random.default_rng(args.seed)
    examples = []
    starts = np.cumsum([0] + data.task_lengths)
    for index in range(args.warmup + args.runs):
        task = index % len(data.transforms)
        examples.append(example(data, int(rng.integers(starts[task], starts[task + 1]))))
    policy.accelerate(examples[0][1], args.backend)
    modes = args.modes or list(policy.model.gears) + (["router"] if policy.router else [])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for steps in args.steps:
        for mode in modes:
            samples, gears = [], []
            per_task = defaultdict(list)
            generator = torch.Generator(device=device).manual_seed(args.seed)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            for index, (transform, batch) in enumerate(examples):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter_ns()
                actions, trace = policy.sample(batch, mode, steps, generator)
                chunk = transform.restore(actions).clamp(-1, 1).cpu()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if not torch.isfinite(chunk).all():
                    raise ValueError("Non-finite inference")
                if index >= args.warmup:
                    samples.append(elapsed)
                    gears.extend(trace)
                    per_task[transform.task["name"]].append(elapsed)
            mean = float(np.mean(samples))
            log(output, mode=str(mode), router=policy.router.name if mode == "router" else None,
                identity=policy.identity, steps=steps, backend=args.backend, batch=1, runs=args.runs,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                precision="bf16" if policy.bf16 and device.type == "cuda" else "fp32",
                ms=mean, p50=float(np.median(samples)), p95=float(np.percentile(samples, 95)),
                hz=1000 / mean, depth=float(np.mean([DEPTHS[gear] for gear in gears])),
                selected_block_gflops=sum(policy.model.block_flops(gear) for gear in gears) / args.runs / 1e9,
                histogram=np.bincount(gears, minlength=7).tolist(),
                peak_vram_mb=round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else None,
                task_ms={task: float(np.mean(values)) for task, values in per_task.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root")
    parser.add_argument("--router")
    parser.add_argument("--modes", nargs="+")
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--backend", choices=["eager", "compile", "graph"], default="eager")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--output", default="outputs/latency.jsonl")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("Expected positive runs and nonnegative warmup")
    measure(args)


if __name__ == "__main__":
    main()
