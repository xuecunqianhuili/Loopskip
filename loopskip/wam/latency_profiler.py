"""Isolated Batch=1 Wall-Clock Latency Profiler (RTX 3090 / A800) for LoopedWAM-Skip with Component Breakdown."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .policy import WAMSkipPolicy


def profile(args) -> None:
    device = torch.device(args.device)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Synthetic realistic 224x448 dual-view observations + varied proprioception & contact pulses
    rng = np.random.default_rng(args.seed)
    total_obs = args.warmup + args.runs
    images = [torch.from_numpy(rng.uniform(-1.0, 1.0, size=(3, 224, 448)).astype(np.float32)) for _ in range(total_obs)]
    states = [rng.normal(size=(8,)).astype(np.float32) for _ in range(total_obs)]
    contacts = [float(0.05 if (i % 5 == 0) else 0.001) for i in range(total_obs)]
    instructions = [
        "pick up the black bowl between the plate and the ramekin and place it on the plate",
        "put both the alphabet soup and the tomato sauce in the basket",
        "turn on the stove and put the moka pot on it",
        "open the middle drawer of the cabinet",
    ]

    for steps in args.steps:
        for mode in args.modes:
            policy = WAMSkipPolicy(
                args.checkpoint,
                args.dataset_stats or str(Path(args.checkpoint).with_name("dataset_stats.json")),
                args.vae,
                args.wan,
                benchmark="libero",
                router_path=args.router if mode == "router" else None,
                mode=mode,
                steps=steps,
                video_mode=args.video_mode,
                decision_mode=args.decision_mode,
                epsilon=args.epsilon,
                video_threshold=args.video_threshold,
                cost_lambda=args.cost_lambda,
                backend=args.backend,
                device=str(device),
                text_cache=args.text_cache,
            )

            # Warmup all 7 gears first when profiling dynamic router with torch.compile
            if mode == "router" and args.backend == "compile":
                for g in range(7):
                    policy.mode = str(g)
                    policy.infer_with_telemetry(images[0], states[0], instructions[0], contacts[0], sync_timing=True)
                policy.mode = "router"

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            records = []
            for idx in range(total_obs):
                _, telem = policy.infer_with_telemetry(
                    images[idx],
                    states[idx],
                    instructions[idx % len(instructions)],
                    contact_delta=contacts[idx],
                    sync_timing=True,
                )
                if idx >= args.warmup:
                    records.append(telem)

            totals = [r["total_ms"] for r in records]
            gears = [g for r in records for g in r["action_gears"]]
            hist = np.bincount(gears, minlength=7).tolist()
            row = {
                "tag": args.tag or mode,
                "mode": mode,
                "router_family": policy.router.family if policy.router is not None else None,
                "steps": steps,
                "video_mode": args.video_mode,
                "decision_mode": args.decision_mode if mode == "router" else None,
                "epsilon": list(args.epsilon) if mode == "router" else None,
                "video_threshold": args.video_threshold if mode == "router" else None,
                "backend": args.backend,
                "batch_size": 1,
                "runs": args.runs,
                "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "torch_version": torch.__version__,
                "mean_total_ms": round(float(np.mean(totals)), 3),
                "p50_total_ms": round(float(np.median(totals)), 3),
                "p95_total_ms": round(float(np.percentile(totals, 95)), 3),
                "chunk_hz": round(1000.0 / float(np.mean(totals)), 2),
                "mean_vae_ms": round(float(np.mean([r["vae_ms"] for r in records])), 3),
                "mean_video_prefill_ms": round(float(np.mean([r["video_prefill_ms"] for r in records])), 3),
                "mean_router_ms": round(float(np.mean([r["router_ms"] for r in records])), 3),
                "mean_action_denoise_ms": round(float(np.mean([r["action_denoise_ms"] for r in records])), 3),
                "mean_action_depth": round(float(np.mean([r["mean_action_depth"] for r in records])), 2),
                "mean_video_depth": round(float(np.mean([r["video_depth"] for r in records])), 2),
                "fast12_video_fraction": round(float(np.mean([r["video_mode"] == "fast12" for r in records])), 4),
                "gear_histogram": hist,
                "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else None,
            }
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--router")
    p.add_argument("--dataset-stats")
    p.add_argument("--vae", default="checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
    p.add_argument("--wan", default="checkpoints/Wan2.1-T2V-1.3B")
    p.add_argument("--text-cache")
    p.add_argument("--modes", nargs="+", default=["0", "1", "2", "3", "4", "5", "6", "router"])
    p.add_argument("--steps", type=int, nargs="+", default=[2, 5, 10])
    p.add_argument("--video-mode", default="auto", choices=("auto", "full30", "fast12"))
    p.add_argument("--decision-mode", default="error_threshold", choices=("error_threshold", "lagrangian", "classify"))
    p.add_argument("--epsilon", type=float, nargs=2, default=(0.08, 0.16))
    p.add_argument("--video-threshold", type=float, default=0.12)
    p.add_argument("--cost-lambda", type=float, default=0.0)
    p.add_argument("--backend", default="compile", choices=("eager", "compile"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="")
    p.add_argument("--output", default="results/libero/latency_3090/latency_breakdown.jsonl")
    args = p.parse_args()
    if "router" in args.modes and not args.router:
        args.modes = [m for m in args.modes if m != "router"]
    profile(args)


if __name__ == "__main__":
    main()
