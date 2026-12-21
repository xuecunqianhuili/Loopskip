"""LIBERO-40 Closed-Loop Evaluator for LoopedWAM-Skip with Full Telemetry Recording into results/libero/.

Follows the exact FastWAM / LoopedWAM LIBERO evaluation protocol:
  - 4 suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`) x 10 tasks x 50 official initial states
  - Prediction and replanning horizons are stored in the checkpoint (32/10 or 8/8).
  - SETTLING_STEPS = 30 open-gripper settling steps, MAX_STEPS = 400 (Spatial/Object/Goal) or 700 (Long)
  - Saves task-level JSONs, episode traces, Action Jerk (2nd/3rd diff), depth histograms, latency breakdown, and summary.json
"""
from __future__ import annotations

import argparse
import json
import gc
import sys
from concurrent.futures import ProcessPoolExecutor
from queue import Empty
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


def format_views(views):
    import torch
    from torchvision.transforms.functional import resize

    views = [
        resize(torch.from_numpy(view).permute(2, 0, 1).float() / 255.0, [224, 224], antialias=True)
        for view in views
    ]
    return (torch.cat(views, dim=-1) * 2.0 - 1.0).contiguous()


def observation_state(obs):
    return np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]])


def format_observation(obs):
    return format_views(camera_images(obs)), observation_state(obs)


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
    from .harness import evaluate_task

    return task_statistics(policy, suite_name, task_id, args, evaluate_task(policy, suite_name, task_id, args))


def task_statistics(policy, suite_name, task_id, args, recorded):
    instruction, episodes, provenance = recorded
    if args.official:
        successes = sum(int(e["success"]) for e in episodes)
        return dict(suite=suite_name, task=task_id, instruction=instruction, seed=args.seed,
                    successes=successes, trials=len(episodes), episodes=episodes,
                    run_config=args.run_config, evaluator=provenance)

    gear_hist = np.zeros(7, dtype=np.int64)
    all_action_depths, all_video_depths = [], []
    timing_acc = {k: [] for k in ("vae_ms", "video_prefill_ms", "router_ms", "action_denoise_ms", "total_ms")}
    for episode in episodes:
        trace = episode["trace"]
        depths = [d for row in trace for d in row["action_depths"]]
        video = [row["video_depth"] for row in trace]
        episode.update(mean_action_depth=round(float(np.mean(depths)), 3),
                       mean_video_depth=round(float(np.mean(video)), 3),
                       fast12_video_fraction=round(float(np.mean([r["video_mode"] == "fast12" for r in trace])), 4))
        all_action_depths.extend(depths)
        all_video_depths.extend(video)
        for row in trace:
            for gear in row["action_gears"]:
                gear_hist[gear] += 1
            for k in timing_acc:
                timing_acc[k].append(row[k])

    succ_count = sum(int(e["success"]) for e in episodes)
    jerks2 = [e["jerk_2nd_mse"] for e in episodes if e["jerk_2nd_mse"] is not None]
    jerks3 = [e["jerk_3rd_mse"] for e in episodes if e["jerk_3rd_mse"] is not None]
    return {
        "suite": suite_name,
        "task_id": task_id,
        "action_horizon": policy.action_horizon,
        "executed_actions": policy.exec_prefix,
        "run_config": args.run_config,
        "task_name": provenance["task_name"],
        "instruction": instruction,
        "evaluator": provenance,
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


def worker(gpu: str, plans, finished) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_GL"] = "egl"
    # Keep both CUDA and the CPU simulation pool alive across the campaign.
    ctx = mp.get_context("spawn")
    size = max(args.envs_per_gpu for args, _ in plans)
    with ProcessPoolExecutor(size, mp_context=ctx) as pool:
        for job, (args, queue) in enumerate(plans):
            run_config(gpu, args, queue, pool)
            gc.collect()
            finished.put((job, gpu))


def run_config(gpu, args, queue, pool):
    print(f"GPU {gpu} loading {args.out}, envs={args.envs_per_gpu}", flush=True)
    if args.official:
        from loopedwam.policy import Policy

        policy = Policy(args.checkpoint, args.dataset_stats, args.vae, args.wan, benchmark="libero",
                        action_loops=args.action_loops, steps=args.steps, seed=args.seed, text_cache=args.text_cache)
        if not policy.elastic:
            args.envs_per_gpu = 1
    else:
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
    def tasks():
        if args.envs_per_gpu > 1:
            from .harness import parallel_tasks
            for suite, task, recorded in parallel_tasks(policy, args, queue, pool):
                yield suite, task, task_statistics(policy, suite, task, args, recorded)
        else:
            while (item := queue.get()) is not None:
                yield item[0], item[1], run_task(policy, *item, args)

    for suite_name, task_id, result in tasks():
        path = task_path(args, suite_name, task_id)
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
                    "success_rate": round(result["successes"] / result["trials"], 4),
                    "mean_action_depth": result.get("mean_action_depth"),
                    "mean_video_depth": result.get("mean_video_depth"),
                }
            ),
            flush=True,
        )


def git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def task_path(args, suite, task_id):
    name = f"task{task_id}.json" if args.official else f"task{task_id:02d}.json"
    return Path(args.out) / suite / name


def compatible_task(args, suite, task_id, result):
    if (result.get("suite") != suite or result.get("task", result.get("task_id")) != task_id
            or result.get("trials") != args.trials or result.get("seed") != args.seed
            or [e["episode"] for e in result["episodes"]] != list(range(args.trials))
            or sum(int(e["success"]) for e in result["episodes"]) != result.get("successes")):
        return False
    if "run_config" in result:
        return result["run_config"] == args.run_config
    # Only two native jobs were already under way when the harness was introduced.
    native = {"teacher_loopedwam_n10": ("LoopedWAM", 4, 10), "loopedwam_e_ka1_n2": ("LoopedWAM-E", 1, 2)}
    return (args.official and args.trials == 50 and args.seed == 42 and args.max_steps is None
            and native.get(Path(args.out).name) == (Path(args.checkpoint).parent.name, args.action_loops, args.steps))


def check_worker_exits(args, exits):
    """A worker may fail at startup before taking any item from the shared queue."""
    failed = {gpu: code for gpu, code in exits.items() if code != 0}
    if not failed:
        return
    for suite in args.suites:
        limit = args.max_steps or MAX_STEPS[suite]
        for task in args.tasks:
            path = task_path(args, suite, task)
            try:
                result = json.loads(path.read_text())
                if not compatible_task(args, suite, task, result) or not all(
                    isinstance(ep["success"], bool) and 0 < ep["steps"] <= limit
                    for ep in result["episodes"]
                ):
                    raise ValueError("incomplete or incompatible episodes")
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                raise SystemExit(
                    f"Rollout worker exits {failed}, invalid task {path} ({exc}). "
                    "Completed tasks are preserved for resume."
                ) from exc
    print(f"Warning: rollout worker exits {failed}. All requested tasks verified, summarizing.", flush=True)


def summarize_official(args):
    suites, sources = {}, {}
    for suite in args.suites:
        rows = [json.loads(task_path(args, suite, t).read_text()) for t in args.tasks]
        for row in rows:
            source = row.get("evaluator", {}).get("framework", "native_loopedwam")
            sources[source] = sources.get(source, 0) + 1
        successes, trials = sum(r["successes"] for r in rows), sum(r["trials"] for r in rows)
        suites[suite] = dict(success_rate=successes / trials, successes=successes, trials=trials,
                             per_task=[r["successes"] / r["trials"] for r in rows])
    summary = dict(checkpoint=args.checkpoint, action_loops=args.action_loops, steps=args.steps,
                   seed=args.seed, suites=suites, evaluator_tasks=sources,
                   average=float(np.mean([s["success_rate"] for s in suites.values()])))
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def summarize(args) -> None:
    import torch

    out = Path(args.out)
    suites_summary = {}
    tot_succ, tot_trials = 0, 0
    action_depths, video_depths, jerks2, total_ms_list = [], [], [], []
    hist_total = np.zeros(7, dtype=np.int64)

    for suite_name in args.suites:
        task_files = [out / suite_name / f"task{t:02d}.json" for t in args.tasks]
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
        "action_horizon": results[0]["action_horizon"],
        "executed_actions": results[0]["executed_actions"],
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


def prepare_run(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--official", action="store_true", help="Run the original fixed 32/10 LoopedWAM policy")
    p.add_argument("--action-loops", type=int, default=4, choices=(1, 2, 4))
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
    p.add_argument("--envs-per-gpu", type=int, default=int(os.getenv("WAM_ENVS_PER_GPU", "1")))
    p.add_argument("--max-batch-size", type=int, default=int(os.getenv("WAM_MAX_BATCH", "8")))
    p.add_argument("--batch-wait-ms", type=float, default=float(os.getenv("WAM_BATCH_WAIT_MS", "15")))
    p.add_argument("--fast-render", action=argparse.BooleanOptionalAction, default=os.getenv("WAM_FAST_RENDER") == "1")
    p.add_argument("--videos", type=int, default=0, help="Number of episodes per task to save MP4 videos")
    p.add_argument("--tag", default="")
    p.add_argument("--out", required=True, help="Target results directory (e.g., results/libero/dynamic_routing/joint_n2)")
    args = p.parse_args(argv)
    if min(args.envs_per_gpu, args.max_batch_size) < 1 or args.batch_wait_ms < 0:
        p.error("Invalid number of environments or batch settings")
    if args.rolling_noise or args.backend == "compile":
        args.envs_per_gpu = 1

    args.suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    args.dataset_stats = args.dataset_stats or str(Path(args.checkpoint).with_name("dataset_stats.json"))
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    from loopskip.data.libero_datamodule import benchmark_module

    benchmark_module()
    args.tasks = args.tasks if args.tasks is not None else list(range(10))
    if len(set(args.tasks)) != len(args.tasks) or not set(args.tasks) <= set(range(10)) or not 1 <= args.trials <= 50:
        p.error("Use distinct task IDs 0..9 and 1..50 official initial states")
    # Resume only within the same protocol, including weights, seeds and episode limits.
    runtime = ("out", "gpus", "tasks", "suites", "videos", "envs_per_gpu", "max_batch_size",
               "batch_wait_ms", "fast_render")
    params = {k: v for k, v in vars(args).items() if k not in runtime}
    for key in ("checkpoint", "router", "dataset_stats", "vae"):
        if params[key]:
            path = Path(params[key]).resolve()
            params[key] = [str(path), path.stat().st_size, path.stat().st_mtime_ns]
    args.run_config = json.loads(json.dumps(params))
    todo = []
    for suite in args.suites:
        for task in args.tasks:
            path = task_path(args, suite, task)
            if not path.exists():
                todo.append((suite, task))
            elif not compatible_task(args, suite, task, json.loads(path.read_text())):
                p.error(f"Incompatible run in {path}, select a separate output directory")
    return args, todo


def finish(args):
    if args.official:
        summarize_official(args)
    else:
        summarize(args)


def main():
    argv = sys.argv[1:]
    runs = [argv]
    if len(argv) == 2 and argv[0] == "--plan":
        runs = [json.loads(line) for line in Path(argv[1]).read_text().splitlines() if line.strip()]
    ctx = mp.get_context("spawn")
    plans, outputs, gpus = [], set(), None
    for run_args in runs:
        args, todo = prepare_run(run_args)
        if not todo:
            if not (Path(args.out) / "summary.json").exists():
                finish(args)
            continue
        devices = [g.strip() for g in args.gpus.split(",") if g.strip()]
        if not devices or len(set(devices)) != len(devices) or (gpus and devices != gpus):
            raise SystemExit("Use a single list of distinct GPUs for a plan")
        if Path(args.out).resolve() in outputs:
            raise SystemExit(f"Duplicate output directory {args.out}")
        outputs.add(Path(args.out).resolve())
        gpus = devices
        queue = ctx.Queue()
        for item in todo + [None] * len(gpus):
            queue.put(item)
        plans.append((args, queue))

    if not plans:
        return
    finished = ctx.Queue()
    workers = [ctx.Process(target=worker, args=(gpu, plans, finished)) for gpu in gpus]
    for w in workers:
        w.start()
    completed = [set() for _ in plans]
    # Each queue has one sentinel per GPU. A faster GPU can start the next
    # configuration while the other finishes its last shards.
    while any(w.is_alive() for w in workers):
        try:
            idx, gpu = finished.get(timeout=2)
        except Empty:
            continue
        completed[idx].add(gpu)
        if len(completed[idx]) == len(gpus):
            finish(plans[idx][0])
    for w in workers:
        w.join()
    exits = {gpu: w.exitcode for gpu, w in zip(gpus, workers)}
    for (args, _), done in zip(plans, completed):
        if len(done) < len(gpus):
            check_worker_exits(args, exits)
            finish(args)


if __name__ == "__main__":
    main()
