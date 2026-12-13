"""Spawn one independent inference/simulation worker per requested device."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
import h5py
import numpy as np
import torch
from torch.nn import functional as F
from loopskip.data.robomimic_datamodule import denormalize_actions, _pad
from loopskip.eval.oracle_labeller import OraclePolicy, checkpoint_digest
from loopskip.flow.rectified_flow import sample
from loopskip.train_router import load_router
from loopskip.utils.runtime import load_model, seed_all, append_json


def make_env(task, spec, seed, video=False):
    backend = spec.get("backend", "robomimic")
    if backend == "robomimic":
        import robomimic.utils.env_utils as EU
        import robomimic.utils.obs_utils as OU
        OU.initialize_obs_utils_with_obs_specs({"obs": {"low_dim": spec["proprio_keys"], "rgb": spec.get("image_keys", [])}})
        with h5py.File(task["path"], "r") as f:
            metadata = json.loads(f["data"].attrs["env_args"])
        # robosuite 1.5 uses an environment-owned Generator, independent of np.seed.
        import inspect
        from robosuite.environments.base import REGISTERED_ENVS
        if "seed" in inspect.signature(REGISTERED_ENVS[metadata["env_name"]].__init__).parameters:
            metadata["env_kwargs"]["seed"] = seed
        env = EU.create_env_from_metadata(metadata, render=False, render_offscreen=video or bool(spec.get("image_keys")), use_image_obs=bool(spec.get("image_keys")))
        if hasattr(env.env, "rng"):
            env.env.rng = np.random.default_rng(seed)
        return env, None
    if backend == "libero":
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
        suite = benchmark.get_benchmark_dict()[task["suite"]]()
        env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task["task_index"]),
                                 camera_heights=spec.get("image_size", 128), camera_widths=spec.get("image_size", 128))
        env.seed(seed)
        return env, suite.get_task_init_states(task["task_index"])
    raise ValueError(f"Unsupported simulator {backend}; use robomimic or libero")


def prepare_observation(raw, spec, task, task_id, cfg, stats, device):
    raw = dict(raw)
    if spec.get("backend") == "libero":
        from robosuite.utils.transform_utils import quat2axisangle
        raw["ee_pos"] = raw["robot0_eef_pos"]
        raw["ee_ori"] = quat2axisangle(raw["robot0_eef_quat"])
        raw["gripper_states"] = raw["robot0_gripper_qpos"]
        raw["agentview_rgb"] = raw.get("agentview_image")
        raw["eye_in_hand_rgb"] = raw.get("robot0_eye_in_hand_image")
    q = np.concatenate([np.asarray(raw[k]).reshape(-1) for k in spec["proprio_keys"]]).astype(np.float32)
    pd = len(q)
    q = (_pad(q, cfg.proprio_dim) - np.asarray(stats["proprio"]["mean"])) / np.asarray(stats["proprio"]["std"])
    q[pd:] = 0
    obs = {"proprio": torch.tensor(q, device=device, dtype=torch.float32)[None], "task_id": torch.tensor([task_id], device=device)}
    if cfg.language_dim:
        obs["language"] = torch.tensor(task["language"], device=device, dtype=torch.float32)[None]
    if cfg.num_views:
        images = []
        for key in spec["image_keys"]:
            array = np.asarray(raw[key])
            if spec.get("rollout_flip_vertical", False):
                array = array[::-1]
            tensor = torch.from_numpy(array.copy())
            if tensor.shape[-1] == 3:
                tensor = tensor.permute(2, 0, 1)
            tensor = tensor.float() / 255 if tensor.dtype == torch.uint8 else tensor.float()
            images.append(F.interpolate(tensor[None], size=(spec.get("image_size", 84),) * 2, mode="bilinear", align_corners=False)[0])
        obs["images"] = torch.stack(images)[None].to(device)
    return obs


def run_episode(model, ckpt, router, compiled, job, args, device):
    task_id, mode, episode = job
    task, spec = ckpt["data_spec"]["tasks"][task_id], ckpt["data_spec"]
    seed = args["seed"] + task_id * 100000 + episode
    seed_all(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    env, init_states = make_env(task, spec, seed, args["video"])
    writer = None
    video_path = None
    actions, traces, times = [], [], []
    selected, success, step = [], False, 0
    max_steps = args["max_steps"] or task.get("horizon", 500)
    try:
        if args["video"]:
            import imageio.v2 as imageio
            video_path = str(Path(args["output"]) / f"task{task_id:02d}_{mode}_ep{episode:04d}.mp4")
            writer = imageio.get_writer(video_path, fps=20 / args["video_stride"])
        raw = env.reset()
        if init_states is not None:
            raw = env.set_init_state(init_states[episode % len(init_states)])
            for _ in range(args["settle_steps"]):
                raw, _, _, _ = env.step(np.zeros(model.cfg.action_dim))
        initial_state = env.get_sim_state() if spec.get("backend") == "libero" else env.get_state()["states"]
        initial_state_hash = hashlib.sha256(np.asarray(initial_state).tobytes()).hexdigest()
        oracle = OraclePolicy(args["epsilon_start"], args["epsilon_end"]) if mode == "oracle" else None
        while step < max_steps and not success:
            obs = prepare_observation(raw, spec, task, task_id, model.cfg, ckpt["stats"], device)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args["bf16"] and device.startswith("cuda")):
                chunk, trace = sample(model, obs, args["steps"], gear=int(mode[4:]) if mode.startswith("gear") else 6,
                                      router=router if mode == "router" else None, oracle=oracle, compiled=compiled, generator=generator)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
            for row in trace:
                traces.append({"physical_step": step, **row})
                selected.append(row["depth"])
            chunk = denormalize_actions(chunk, ckpt["stats"])[0].cpu().numpy()
            action_dim = task.get("action_dim", model.cfg.action_dim)
            for action in chunk[:min(args["action_steps"], max_steps - step), :action_dim]:
                action = np.clip(action, -1, 1)
                raw, _, done, _ = env.step(action)
                actions.append(action.tolist())
                step += 1
                if writer is not None and step % args["video_stride"] == 0:
                    if spec.get("backend") == "libero":
                        frame = raw["agentview_image"][::-1].copy()
                    else:
                        frame = env.render(mode="rgb_array", height=256, width=256, camera_name="agentview")
                    writer.append_data(frame)
                success = bool(env.check_success() if spec.get("backend") == "libero" else env.is_success()["task"])
                if success or done:
                    break
            if done:
                break
    finally:
        if writer is not None:
            writer.close()
        if hasattr(env, "close"):
            env.close()
        elif hasattr(env, "env") and hasattr(env.env, "close"):
            env.env.close()
    array = np.asarray(actions)
    return {"task": task["name"], "task_id": task_id, "group": task.get("group", "unspecified"),
            "policy": mode, "episode": episode, "seed": seed, "initial_state_sha256": initial_state_hash, "success": success, "env_steps": step,
            "mean_selected_depth": float(np.mean(selected)), "mean_chunk_ms": float(np.mean(times)),
            "action_second_difference_mse": float(np.mean(np.diff(array, n=2, axis=0)**2)) if len(array) > 2 else None,
            "action_third_difference_mse": float(np.mean(np.diff(array, n=3, axis=0)**2)) if len(array) > 3 else None,
            "trace": traces, "actions": actions, "video_path": video_path,
            "oracle_latency_includes_all_gears": mode == "oracle", "error": None}


def worker(device, jobs, args):
    os.environ.setdefault("MUJOCO_GL", "egl")
    torch.set_num_threads(args["cpu_threads"])
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    model, ckpt = load_model(args["checkpoint"], device)
    if args["action_steps"] > model.cfg.horizon:
        raise ValueError("action_steps must not exceed prediction horizon")
    router = load_router(args["router"], device, args["backbone_sha256"]) if args["router"] else None
    compiled = model.compile_gears() if args["compile"] else None
    for task, mode, episode in jobs:
        path = Path(args["output"]) / f"task{task:02d}_{mode}_ep{episode:04d}.json"
        if path.exists() and not args["retry_errors"]:
            continue
        if path.exists() and json.loads(path.read_text()).get("error") is None:
            continue
        try:
            result = run_episode(model, ckpt, router, compiled, (task, mode, episode), args, device)
        except Exception:
            result = {"task_id": task, "policy": mode, "episode": episode, "success": None, "error": traceback.format_exc()}
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result))
        temporary.replace(path)
        print(json.dumps({"file": str(path), "success": result["success"], "error": result["error"]}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--router")
    p.add_argument("--output", required=True)
    p.add_argument("--devices", nargs="+", default=["cuda:0"])
    p.add_argument("--policies", nargs="+", default=[f"gear{g}" for g in range(7)])
    p.add_argument("--tasks", nargs="+", type=int)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--max-steps", type=int, help="Default: task manifest horizon, else 500")
    p.add_argument("--action-steps", type=int, default=8)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--settle-steps", type=int, default=10)
    p.add_argument("--epsilon-start", type=float, default=.01)
    p.add_argument("--epsilon-end", type=float, default=.01)
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--video-stride", type=int, default=4)
    p.add_argument("--retry-errors", action="store_true")
    args = vars(p.parse_args())
    valid = {f"gear{g}" for g in range(7)} | {"oracle", "router"}
    if set(args["policies"]) - valid or ("router" in args["policies"] and not args["router"]):
        p.error("Policies must be gear0..gear6, oracle or router; router requires --router")
    if min(args["episodes"], args["steps"], args["action_steps"], args["max_steps"] if args["max_steps"] is not None else 1, args["video_stride"]) < 1:
        p.error("Episode, flow and action step counts must be positive")
    ckpt = torch.load(args["checkpoint"], weights_only=False, map_location="cpu")
    args["backbone_sha256"] = checkpoint_digest(args["checkpoint"])
    args["router_sha256"] = checkpoint_digest(args["router"]) if args["router"] else None
    out = Path(args["output"])
    out.mkdir(parents=True, exist_ok=True)
    signature = {k: v for k, v in args.items() if k not in ("retry_errors", "devices", "output", "cpu_threads")}
    manifest = out / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        raise ValueError("Output belongs to a different experiment; use a new output directory")
    manifest.write_text(json.dumps(signature, indent=2))
    tasks = args["tasks"] if args["tasks"] is not None else range(len(ckpt["data_spec"]["tasks"]))
    jobs = [(t, m, e) for t in tasks for m in args["policies"] for e in range(args["episodes"])]
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=worker, args=(d, jobs[i::len(args["devices"])], args)) for i, d in enumerate(args["devices"])]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    failures = [p.exitcode for p in processes if p.exitcode]
    records = [json.loads(p.read_text()) for p in out.glob("task*_ep*.json")]
    errors = sum(r["error"] is not None for r in records)
    if failures or errors or len(records) != len(jobs):
        raise SystemExit(f"Incomplete rollout: worker exits={failures}, episode errors={errors}, saved={len(records)}/{len(jobs)}")


if __name__ == "__main__":
    main()
