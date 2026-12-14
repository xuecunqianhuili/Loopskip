import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from loopskip.data.chunks import Transform
from loopskip.models.elastic_dit import DEPTHS
from loopskip.policy import Policy
from .environments import Libero, Robomimic


def episode(policy, simulator, transform, mode, number, args, directory):
    task = transform.task
    generator = torch.Generator(device=policy.device).manual_seed(args.seed + number)
    obs = simulator.reset(number)
    initial = np.asarray(simulator.env.sim.get_state().flatten())
    digest = hashlib.sha256(initial.tobytes()).hexdigest()
    actions, trace, frames = [], [], []
    previous = obs["robot0_gripper_qpos"].copy()
    success = False
    limit = args.limit or task["limit"]
    while len(actions) < limit and not success:
        start = time.perf_counter_ns()
        state, images = simulator.observe(obs)
        delta = np.linalg.norm(obs["robot0_gripper_qpos"] - previous)
        inputs = transform.observation(state, delta, images)
        batch = {key: value[None] for key, value in inputs.items()}
        normalized, gears = policy.sample(batch, mode, args.steps, generator, args.epsilon, args.contact_weight,
                                          args.gripper_weight, args.oracle_family)
        chunk = transform.restore(normalized).clamp(-1, 1).cpu().numpy()
        if args.smooth:
            from scipy.signal import savgol_filter

            chunk[:, :-1] = savgol_filter(chunk[:, :-1], 5, 2, axis=0).clip(-1, 1)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if not np.isfinite(chunk).all():
            raise ValueError("Non-finite action chunk")
        trace.append(dict(frame=len(actions), gears=gears, ms=elapsed, contact=float(delta)))
        for action in chunk[:min(args.execute, limit - len(actions))]:
            if number < args.videos:
                frames.append(np.ascontiguousarray(simulator.frame(obs)))
            previous = obs["robot0_gripper_qpos"].copy()
            actions.append(action.tolist())
            obs, success = simulator.step(action)
            if success:
                break
    if frames:
        imageio.mimwrite(directory / f"episode_{number:03d}.mp4", frames, fps=20, macro_block_size=2)
    def difference(order):
        return float(np.mean(np.diff(actions, n=order, axis=0) ** 2)) if len(actions) > order else None

    return dict(episode=number, seed=args.seed, success=success, actions=actions, trace=trace,
                initial_state_sha256=digest, jerk=difference(2), third_difference_mse=difference(3))


def evaluate(policy, task_id, mode, args, gpu):
    transform = Transform(policy.metadata, task_id)
    task = transform.task
    name = policy.router.name if mode == "router" else str(mode)
    if name == "oracle" and args.oracle_family != "joint":
        name += "_" + args.oracle_family
    directory = Path(args.output) / policy.identity / f"k{args.steps}" / name / task["name"]
    directory.mkdir(exist_ok=True, parents=True)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    env_type = Robomimic if task["suite"] == "robomimic" else Libero
    simulator = env_type(task, gpu, args.videos > 0, args.seed)
    temporary = directory / "episodes.tmp"
    solved, counts, times, costs = [], [], [], []
    try:
        with temporary.open("w") as output:
            for number in range(args.episodes):
                result = episode(policy, simulator, transform, mode, number, args, directory)
                solved.append(result["success"])
                for chunk in result["trace"]:
                    counts.extend(DEPTHS[gear] for gear in chunk["gears"])
                    costs.append(sum(policy.model.block_flops(gear) for gear in chunk["gears"]) / 1e9)
                    times.append(chunk["ms"])
                print(json.dumps(result, allow_nan=False), file=output, flush=True)
    finally:
        simulator.env.close()
    temporary.replace(directory / "episodes.jsonl")
    summary = dict(task=task["name"], suite=task["suite"], mode=name, identity=policy.identity,
                   regime=policy.model.regime, benchmark=policy.data["benchmark"],
                   params=sum(param.numel() for param in policy.model.parameters()),
                   episodes=len(solved), success=float(np.mean(solved)), depth=float(np.mean(counts)),
                   selected_block_gflops=float(np.mean(costs)),
                   ms=float(np.mean(times)), options=vars(args))
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    print(task["name"], name, summary["success"], summary["depth"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--router")
    parser.add_argument("--output", default="outputs/rollouts")
    parser.add_argument("--modes", nargs="+")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--steps", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--execute", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--videos", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epsilon", type=float, nargs=2, default=(0.15, 0.30))
    parser.add_argument("--contact-weight", type=float, default=50.0)
    parser.add_argument("--gripper-weight", type=float, default=5.0)
    parser.add_argument("--oracle-family", choices=("joint", "skip", "loop"), default="joint")
    parser.add_argument("--backend", choices=("eager", "compile", "graph"), default="eager")
    parser.add_argument("--smooth", action="store_true")
    args = parser.parse_args()
    if min(args.episodes, args.execute, args.limit if args.limit is not None else 1) < 1:
        parser.error("Positive episodes, execute and limit required")
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    os.environ.setdefault("MUJOCO_GL", "egl")
    gpu = local
    if args.device == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible:
            gpu = int(visible.split(",")[local])
        torch.cuda.set_device(local)
    if world > 1:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    else:
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", str(gpu))
    policy = Policy(args.checkpoint, args.device, args.router)
    modes = args.modes or list(policy.model.gears)
    tasks = policy.metadata["tasks"]
    if args.tasks and not set(args.tasks) <= {task["name"] for task in tasks}:
        parser.error("Requested task is absent from checkpoint")
    jobs = [(index, mode) for index, task in enumerate(tasks) if not args.tasks or task["name"] in args.tasks
            for mode in modes]
    if args.backend != "eager" and rank < len(jobs):
        transform = Transform(policy.metadata, 0)
        size = policy.metadata["image_size"]
        images = [np.zeros((size, size, 3), dtype=np.uint8) for _ in transform.task["cameras"]]
        dummy = transform.observation(transform.state.offset * 0, 0.0, images)
        batch = {key: value[None] for key, value in dummy.items()}
        policy.accelerate(batch, args.backend)
        for mode in modes:
            policy.sample(batch, mode, args.steps, torch.Generator(device=policy.device))
        if args.device == "cuda":
            torch.cuda.synchronize()
    for task_id, mode in jobs[rank::world]:
        evaluate(policy, task_id, mode, args, gpu)


if __name__ == "__main__":
    main()
