"""Batch=1 synchronized wall-clock latency including encoding, routing and K steps."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from loopskip.data import TrajectoryDataset
from loopskip.flow.rectified_flow import sample
from loopskip.eval.oracle_labeller import checkpoint_digest
from loopskip.train_router import load_router
from loopskip.utils.runtime import load_model, to_device, runtime_metadata, seed_all


def benchmark(args):
    if args.iterations < 1 or args.warmup < 1:
        raise ValueError("Warmup and iterations must be positive")
    seed_all(args.seed)
    torch.set_num_threads(args.cpu_threads)
    model, ckpt = load_model(args.checkpoint, args.device)
    dataset = TrajectoryDataset(ckpt["data_spec"], model.cfg, "val", ckpt["stats"])
    # Cycle through observations to measure dynamic routing on more than one state.
    indices = np.linspace(0, len(dataset) - 1, min(args.observations, len(dataset)), dtype=int)
    observations = [to_device({k: v.unsqueeze(0) for k, v in dataset[int(i)]["obs"].items()}, args.device) for i in indices]
    router = load_router(args.router, args.device, checkpoint_digest(args.checkpoint)) if args.router else None
    compiled = model.compile_gears() if args.compile else None
    sync = lambda: torch.cuda.synchronize() if str(args.device).startswith("cuda") else None
    rows = []
    modes = list(args.gears) + (["router"] if router is not None else [])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16 and str(args.device).startswith("cuda")):
        for steps in args.steps:
            for mode in modes:
                call = lambda obs: sample(model, obs, steps=steps, gear=mode if isinstance(mode, int) else 6,
                                          router=router if mode == "router" else None, compiled=compiled, record=False)
                # Compile/warm all gears before adaptive dispatch; never time compilation.
                if mode == "router" and compiled:
                    for gear in router.allowed_gears:
                        for _ in range(args.warmup):
                            sample(model, observations[0], steps, gear=gear, compiled=compiled, record=False)
                warm_start = time.perf_counter()
                for i in range(args.warmup):
                    call(observations[i % len(observations)])
                sync()
                warm_seconds = time.perf_counter() - warm_start
                times = []
                if str(args.device).startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                for i in range(args.iterations):
                    sync()
                    start = time.perf_counter()
                    call(observations[i % len(observations)])
                    sync()
                    times.append((time.perf_counter() - start) * 1000)
                row = {"policy": f"gear{mode}" if isinstance(mode, int) else mode, "steps": steps, "batch_size": 1,
                       "mean_ms": float(np.mean(times)), "p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
                       "chunk_hz": 1000 / float(np.mean(times)), "warmup_seconds": warm_seconds,
                       "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20 if str(args.device).startswith("cuda") else None}
                rows.append(row)
                print(json.dumps(row), flush=True)
    metadata = {**runtime_metadata(), "device": args.device, "compiled": args.compile, "bf16": args.bf16,
                "checkpoint": str(Path(args.checkpoint).resolve()), "checkpoint_sha256": checkpoint_digest(args.checkpoint), "parameters": sum(p.numel() for p in model.parameters()),
                "iterations": args.iterations, "cpu_threads": args.cpu_threads, "includes": "encoder + Prelude + host routing + core/Coda + Euler; excludes simulator/image preprocessing",
                "cuda_graphs": "torch.compile reduce-overhead requested; capture eligibility is backend-dependent" if args.compile else "disabled",
                "results": rows}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(metadata, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--router")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--steps", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--gears", nargs="+", type=int, default=list(range(7)))
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--observations", type=int, default=16)
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    benchmark(p.parse_args())


if __name__ == "__main__":
    main()
