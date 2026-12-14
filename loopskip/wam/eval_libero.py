"""LIBERO-40 Closed-Loop Evaluator for LoopedWAM-Skip with Full Telemetry Recording into results/libero/.

Follows the exact FastWAM / LoopedWAM LIBERO evaluation protocol:
  - 4 suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`) x 10 tasks x 50 official initial states
  - ACTION_HORIZON = 32 predicted actions, EXECUTED_ACTIONS = 10 executed before replanning
  - SETTLING_STEPS = 30 open-gripper settling steps, MAX_STEPS = 400 (Spatial/Object/Goal) or 700 (Long)
  - Saves task-level JSONs, episode traces, Action Jerk (2nd/3rd diff), depth histograms, latency breakdown, and summary.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
from pathlib import Path
from typing import List

import numpy as np


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
MAX_STEPS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400, "libero_10": 700}
SETTLING_STEPS = 30
EXECUTED_ACTIONS = 10
NOOP = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
RESOLUTION = 256


def wilson_ci95(successes: int, total: int):
    if total <= 0:
        return [None, None]
    z = 1.96
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64, copy=True)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def camera_images(obs):
    return (
        np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
        np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
    )


def format_observation(obs):
    import torch
    from torchvision.transforms.functional import resize

    views = [
        resize(torch.from_numpy(view).permute(2, 0, 1).float() / 255.0, [224, 224], antialias=True)
        for view in camera_images(obs)
    ]
    image = (torch.cat(views, dim=-1) * 2.0 - 1.0).contiguous()
    state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]])
    return image, state


def to_libero_actions(chunk: np.ndarray) -> np.ndarray:
    actions = np.array(chunk, dtype=np.float32, copy=True)
    actions[:, -1] = np.sign(-(2.0 * actions[:, -1] - 1.0))
    return actions


def action_diff_mse(actions: List[List[float]], order: int):
    if len(actions) <= order:
        return None
    arr = np.asarray(actions, dtype=np.float64)
    return float(np.mean(np.diff(arr[:, :-1], n=order, axis=0) ** 2))


def run_task(policy, suite_name: str, task_id: int, args) -> dict:
    import random
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    task = benchmark.get_benchmark_dict()[suite_name]().get_task(task_id)
    initial_states = torch.load(
        Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file,
        map_location="cpu",
        weights_only=False,
    )
    env = OffScreenRenderEnv(
        bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
        camera_heights=RESOLUTION,
        camera_widths=RESOLUTION,
    )
    env.seed(args.seed)

    episodes = []
    gear_hist = np.zeros(7, dtype=np.int64)
    all_action_depths, all_video_depths = [], []
    timing_acc = {k: [] for k in ("vae_ms", "video_prefill_ms", "router_ms", "action_denoise_ms", "total_ms")}

    try:
        for ep_idx in range(args.trials):
            policy.reset_episode(ep_idx)
            env.reset()
            obs = env.set_init_state(initial_states[ep_idx])
            for _ in range(SETTLING_STEPS):
                obs, _, done, _ = env.step(NOOP)

            sim_state = np.asarray(env.get_sim_state(), dtype=np.float64)
            init_sha256 = hashlib.sha256(sim_state.tobytes()).hexdigest()

            frames, pending, trace, executed_actions = [], [], [], []
            prev_grip = obs["robot0_gripper_qpos"].copy()
            steps, done = 0, False
            max_env_steps = args.max_steps or MAX_STEPS[suite_name]

            while steps < max_env_steps:
                if not pending:
                    image, state = format_observation(obs)
                    contact_delta = float(np.linalg.norm(obs["robot0_gripper_qpos"] - prev_grip))
                    raw_chunk, telem = policy.infer_with_telemetry(
                        image, state, task.language, contact_delta=contact_delta, sync_timing=False
                    )
                    cmd_chunk = to_libero_actions(raw_chunk)
                    pending = cmd_chunk[:EXECUTED_ACTIONS].tolist()

                    for g in telem["action_gears"]:
                        gear_hist[g] += 1
                    all_action_depths.extend(telem["action_depths"])
                    all_video_depths.append(telem["video_depth"])
                    for k in timing_acc:
                        timing_acc[k].append(telem[k])

                    trace.append(
                        {
                            "physical_step": steps,
                            "contact_delta": round(contact_delta, 5),
                            "gripper_cmd": float(pending[0][-1]),
                            **telem,
                        }
                    )

                if args.videos > 0 and ep_idx < args.videos:
                    frames.append(np.concatenate(camera_images(obs), axis=1))

                act = pending.pop(0)
                prev_grip = obs["robot0_gripper_qpos"].copy()
                executed_actions.append(act)
                obs, _, done, _ = env.step(act)
                steps += 1
                if done:
                    break

            ep_act_depths = [d for row in trace for d in row["action_depths"]]
            ep_vid_depths = [row["video_depth"] for row in trace]
            fast12_frac = float(np.mean([row["video_mode"] == "fast12" for row in trace])) if trace else 0.0
            episodes.append(
                {
                    "episode": ep_idx,
                    "seed": args.seed,
                    "initial_state_sha256": init_sha256,
                    "success": bool(done),
                    "steps": steps,
                    "mean_action_depth": round(float(np.mean(ep_act_depths)), 3) if ep_act_depths else None,
                    "mean_video_depth": round(float(np.mean(ep_vid_depths)), 3) if ep_vid_depths else None,
                    "fast12_video_fraction": round(fast12_frac, 4),
                    "jerk_2nd_mse": action_diff_mse(executed_actions, 2),
                    "jerk_3rd_mse": action_diff_mse(executed_actions, 3),
                    "trace": trace,
                }
            )

            if frames:
                import imageio.v2 as imageio

                vpath = Path(args.out) / "videos" / suite_name / f"task{task_id:02d}_ep{ep_idx:03d}_succ{int(done)}.mp4"
                vpath.parent.mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(vpath, frames, fps=20)
    finally:
        env.close()

    succ_count = sum(int(e["success"]) for e in episodes)
    jerks2 = [e["jerk_2nd_mse"] for e in episodes if e["jerk_2nd_mse"] is not None]
    jerks3 = [e["jerk_3rd_mse"] for e in episodes if e["jerk_3rd_mse"] is not None]
    return {
        "suite": suite_name,
        "task_id": task_id,
        "task_name": task.name,
        "instruction": task.language,
        "seed": args.seed,
        "trials": len(episodes),
        "successes": succ_count,
        "success_rate": succ_count / max(1, len(episodes)),
        "wilson_ci95": wilson_ci95(succ_count, len(episodes)),
        "mean_action_depth": round(float(np.mean(all_action_depths)), 3) if all_action_depths else None,
        "mean_video_depth": round(float(np.mean(all_video_depths)), 3) if all_video_depths else None,
        "fast12_video_fraction": round(float(np.mean([d == 12 for d in all_video_depths])), 4) if all_video_depths else 0.0,
        "gear_histogram": gear_hist.tolist(),
        "mean_jerk_2nd_mse": float(np.mean(jerks2)) if jerks2 else None,
        "mean_jerk_3rd_mse": float(np.mean(jerks3)) if jerks3 else None,
        "latency_ms": {k: round(float(np.mean(v)), 3) if v else None for k, v in timing_acc.items()},
        "episodes": episodes,
    }


def worker(gpu: str, args, queue: mp.Queue) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_GL"] = "egl"

    from .policy import WAMSkipPolicy

    policy = WAMSkipPolicy(
        args.checkpoint,
        args.dataset_stats,
        args.vae,
        args.wan,
        benchmark="libero",
        router_path=args.router,
        mode=args.mode,
        steps=args.steps,
        video_mode=args.video_mode,
        decision_mode=args.decision_mode,
        epsilon=args.epsilon,
        video_threshold=args.video_threshold,
        cost_lambda=args.cost_lambda,
        contact_weight=args.contact_weight,
        gripper_weight=args.gripper_weight,
        oracle_family=args.oracle_family,
        fixed_noise=not args.rolling_noise,
        seed=args.seed,
        backend=args.backend,
        device="cuda",
        text_cache=args.text_cache,
    )
    while (item := queue.get()) is not None:
        suite_name, task_id = item
        result = run_task(policy, suite_name, task_id, args)
        path = Path(args.out) / suite_name / f"task{task_id:02d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(path)
        print(
            json.dumps(
                {
                    "gpu": gpu,
                    "suite": suite_name,
                    "task_id": task_id,
                    "success_rate": round(result["success_rate"], 4),
                    "mean_action_depth": result["mean_action_depth"],
                    "mean_video_depth": result["mean_video_depth"],
                }
            ),
            flush=True,
        )


def git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def summarize(args) -> None:
    import torch

    out = Path(args.out)
    suites_summary = {}
    tot_succ, tot_trials = 0, 0
    action_depths, video_depths, jerks2, total_ms_list = [], [], [], []
    hist_total = np.zeros(7, dtype=np.int64)

    for suite_name in args.suites:
        task_files = sorted((out / suite_name).glob("task*.json"))
        results = [json.loads(p.read_text()) for p in task_files]
        s_succ = sum(r["successes"] for r in results)
        s_trials = sum(r["trials"] for r in results)
        tot_succ += s_succ
        tot_trials += s_trials
        for r in results:
            if r["mean_action_depth"] is not None:
                action_depths.append(r["mean_action_depth"])
            if r["mean_video_depth"] is not None:
                video_depths.append(r["mean_video_depth"])
            if r["mean_jerk_2nd_mse"] is not None:
                jerks2.append(r["mean_jerk_2nd_mse"])
            if r["latency_ms"].get("total_ms") is not None:
                total_ms_list.append(r["latency_ms"]["total_ms"])
            hist_total += np.asarray(r["gear_histogram"], dtype=np.int64)

        suites_summary[suite_name] = {
            "tasks_completed": len(results),
            "successes": s_succ,
            "trials": s_trials,
            "success_rate": round(s_succ / max(1, s_trials), 4),
            "wilson_ci95": wilson_ci95(s_succ, s_trials),
            "per_task_success": [round(r["success_rate"], 4) for r in results],
            "mean_action_depth": round(float(np.mean([r["mean_action_depth"] for r in results if r["mean_action_depth"] is not None])), 3) if results else None,
            "mean_video_depth": round(float(np.mean([r["mean_video_depth"] for r in results if r["mean_video_depth"] is not None])), 3) if results else None,
        }

    summary = {
        "experiment_tag": args.tag or out.name,
        "git_commit": git_revision(),
        "torch_version": torch.__version__,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "router": str(Path(args.router).resolve()) if args.router else None,
        "mode": args.mode,
        "steps": args.steps,
        "video_mode": args.video_mode,
        "decision_mode": args.decision_mode,
        "epsilon": list(args.epsilon),
        "video_threshold": args.video_threshold,
        "cost_lambda": args.cost_lambda,
        "fixed_noise": not args.rolling_noise,
        "seed": args.seed,
        "overall": {
            "successes": tot_succ,
            "trials": tot_trials,
            "macro_success_rate": round(float(np.mean([v["success_rate"] for v in suites_summary.values()])), 4) if suites_summary else None,
            "micro_success_rate": round(tot_succ / max(1, tot_trials), 4),
            "wilson_ci95": wilson_ci95(tot_succ, tot_trials),
            "mean_action_depth": round(float(np.mean(action_depths)), 3) if action_depths else None,
            "mean_video_depth": round(float(np.mean(video_depths)), 3) if video_depths else None,
            "action_blocks_per_chunk": round(float(np.mean(action_depths)) * args.steps, 2) if action_depths else None,
            "gear_histogram": hist_total.tolist(),
            "mean_jerk_2nd_mse": float(np.mean(jerks2)) if jerks2 else None,
            "observed_rollout_chunk_ms": round(float(np.mean(total_ms_list)), 3) if total_ms_list else None,
        },
        "suites": suites_summary,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["overall"], indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--router", help="Trained WAMDepthRouter (.pt) for --mode router")
    p.add_argument("--dataset-stats", help="Defaults to dataset_stats.json next to checkpoint")
    p.add_argument("--vae", default="checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
    p.add_argument("--wan", default="checkpoints/Wan2.1-T2V-1.3B")
    p.add_argument("--text-cache", help="Precomputed T5 instruction cache directory")
    p.add_argument("--mode", default="router", help="0..6, oracle, or router")
    p.add_argument("--steps", type=int, default=2, choices=(1, 2, 5, 10))
    p.add_argument("--video-mode", default="auto", choices=("auto", "full30", "fast12"))
    p.add_argument("--decision-mode", default="error_threshold", choices=("error_threshold", "lagrangian", "classify"))
    p.add_argument("--epsilon", type=float, nargs=2, default=(0.08, 0.16))
    p.add_argument("--video-threshold", type=float, default=0.12)
    p.add_argument("--cost-lambda", type=float, default=0.0)
    p.add_argument("--contact-weight", type=float, default=25.0)
    p.add_argument("--gripper-weight", type=float, default=5.0)
    p.add_argument("--oracle-family", default="joint", choices=("joint", "skip", "loop"))
    p.add_argument("--rolling-noise", action="store_true", help="Draw new Gaussian noise each replan instead of fixed seed")
    p.add_argument("--backend", default="eager", choices=("eager", "compile"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--suites", default=",".join(SUITES))
    p.add_argument("--tasks", type=int, nargs="+", help="Optional subset of task IDs 0..9 for smoke checks")
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--max-steps", type=int, help="Optional step cap override for quick smoke runs")
    p.add_argument("--gpus", default="0")
    p.add_argument("--videos", type=int, default=0, help="Number of episodes per task to save MP4 videos")
    p.add_argument("--tag", default="")
    p.add_argument("--out", required=True, help="Target results directory (e.g., results/libero/dynamic_routing/joint_n2)")
    args = p.parse_args()

    args.suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    args.dataset_stats = args.dataset_stats or str(Path(args.checkpoint).with_name("dataset_stats.json"))
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    from loopskip.data.libero_datamodule import benchmark_module

    benchmark_module()
    task_ids = args.tasks if args.tasks is not None else list(range(10))
    todo = [
        (s, t)
        for s in args.suites
        for t in task_ids
        if not (Path(args.out) / s / f"task{t:02d}.json").exists()
    ]
    if todo:
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
        for item in todo + [None] * len(gpus):
            queue.put(item)
        workers = [ctx.Process(target=worker, args=(gpu, args, queue)) for gpu in gpus]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        if any(w.exitcode for w in workers):
            raise SystemExit("One or more rollout workers failed; completed tasks are preserved for resume")
    summarize(args)


if __name__ == "__main__":
    main()
