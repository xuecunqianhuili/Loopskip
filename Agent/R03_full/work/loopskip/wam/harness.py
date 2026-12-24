"""LoopedWAM's paired LIBERO protocol on vla-evaluation-harness (sync mode)."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import nullcontext
import hashlib
import time
import os
import random
import uuid
from pathlib import Path

import numpy as np
import torch
from vla_eval import run, serve_background

from .anticipate import forecast
from .rendering import BoundaryCameras, EGLLease
from vla_eval.benchmarks.base import StepResult
from vla_eval.benchmarks.libero.benchmark import LIBEROBenchmark
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.protocol.numpy_codec import set_image_format
from vla_eval.specs import GRIPPER_CLOSE_POS, IMAGE_RGB, LANGUAGE, POSITION_DELTA, ROTATION_AA, STATE_EEF_POS_AA_GRIP

from .eval_libero import (
    MAX_STEPS, NOOP, RESOLUTION, SETTLING_STEPS, action_diff_mse, camera_images,
    format_views, observation_state, to_libero_actions,
)


class WAMBenchmark(LIBEROBenchmark):
    """Keep the official raw pixels, seed, settling, gripper and physical-step limits."""

    def __init__(self, *, suite, task_id, seed, prefix, max_steps, videos, video_root, fast_render=False):
        super().__init__(suite=suite, seed=seed, num_steps_wait=SETTLING_STEPS,
                         send_wrist_image=True, send_state=True, max_steps=max_steps)
        self.task_id, self.prefix = task_id, prefix
        self.videos, self.video_root = videos, Path(video_root)
        reuse = os.getenv("WAM_REUSE_ASSETS") == "1"
        self.egl = EGLLease(reuse) if fast_render and os.getenv("MUJOCO_GL") == "egl" else None
        self.fast_render = fast_render
        self.cameras = None

    def cleanup(self):
        self._restore_cameras()
        super().cleanup()
        if self.egl:
            self.egl.close()

    def _restore_cameras(self):
        if self.cameras:
            self.cameras.enable(True)
            self.cameras = None

    def get_tasks(self):
        from libero.libero import benchmark, get_libero_path

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        task = benchmark.get_benchmark_dict()[self.suite]().get_task(self.task_id)
        # Scope the numpy-compatible load to the trusted LIBERO init states.
        self.initial_states = torch.load(
            Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file,
            map_location="cpu", weights_only=False,
        )
        return [dict(name=task.language, suite=self.suite, task_id=self.task_id, task_obj=task)]

    def reset(self, task):
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.task_name = task["task_obj"].name
        self.episode = task["episode_idx"]
        obj = task["task_obj"]
        self._restore_cameras()
        with self.egl.acquire() if self.egl else nullcontext():
            if self._env is None:
                self._env = OffScreenRenderEnv(
                    bddl_file_name=str(Path(get_libero_path("bddl_files")) / obj.problem_folder / obj.bddl_file),
                    camera_heights=RESOLUTION, camera_widths=RESOLUTION,
                )
                self._env.seed(self.env_seed)
            self._env.reset()
        obs = self._env.set_init_state(self.initial_states[self.episode])
        if self.fast_render and self.episode >= self.videos:
            self.cameras = BoundaryCameras(self._env, obs)
        for i in range(self.num_steps_wait):
            if self.cameras:
                self.cameras.enable(i + 1 == self.num_steps_wait)
            obs, _, _, _ = self._env.step(NOOP)
        state = np.asarray(self._env.get_sim_state(), dtype=np.float64)
        self.initial_hash = hashlib.sha256(state.tobytes()).hexdigest()
        self.actions, self.frames = [], []
        self.prev_grip = obs["robot0_gripper_qpos"].copy()
        return obs

    def make_obs(self, raw_obs, task):
        step = len(self.actions)
        # PredictModelServer holds the execution prefix. Intermediate steps only
        # consume the buffer, so they need no image encoding or inference.
        if step % self.prefix:
            return {"physical_step": step}
        agent, wrist = camera_images(raw_obs)
        return {
            "physical_step": step, "images": {"agentview": agent, "wrist": wrist},
            "states": observation_state(raw_obs), "task_description": task["name"],
            "contact_delta": float(np.linalg.norm(raw_obs["robot0_gripper_qpos"] - self.prev_grip)),
        }

    def step(self, action):
        cmd = np.asarray(action["actions"], dtype=np.float32)
        if cmd.shape != (7,) or not np.isfinite(cmd).all():
            raise ValueError("Expected a finite 7-D LIBERO command")
        prev_obs = self._last_result.obs
        if self.episode < self.videos:
            self.frames.append(np.concatenate(camera_images(prev_obs), axis=1))
        self.prev_grip = prev_obs["robot0_gripper_qpos"].copy()
        # The server already applied the official gripper conversion, including sign(0).
        self.actions.append(cmd.tolist())
        if self.cameras:
            self.cameras.enable(len(self.actions) % self.prefix == 0)
        obs, reward, done, info = self._env.step(cmd.tolist())
        self._recorder.record_step(action=cmd, reward=float(reward), done=bool(done),
                                   success=bool(done), state=observation_state(obs))
        return StepResult(obs=obs, reward=reward, done=bool(done), info=info)

    def get_step_result(self, step_result):
        if self.frames:
            import imageio.v2 as imageio

            path = self.video_root / self.suite / (
                f"task{self.task_id:02d}_ep{self.episode:03d}_succ{int(step_result.done)}.mp4"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimwrite(path, self.frames, fps=20)
        return {
            "task_name": self.task_name, "success": step_result.done, "initial_state_sha256": self.initial_hash,
            "action_sha256": hashlib.sha256(np.asarray(self.actions, dtype="<f4").tobytes()).hexdigest(),
            "jerk_2nd_mse": action_diff_mse(self.actions, 2), "jerk_3rd_mse": action_diff_mse(self.actions, 3),
        }


class WAMServer(PredictModelServer):
    """One resident policy per GPU, with isolated traces and action buffers per session."""

    def __init__(self, policy, official, batch_size=1, wait_ms=10):
        super().__init__(chunk_size=10 if official else policy.exec_prefix, max_batch_size=batch_size,
                         max_wait_time=wait_ms / 1000)
        self.sessions = {}
        self.calls = self.requests = 0
        self.started = None
        self.policy, self.official = policy, official
        self.query_graphs = None
        if (os.getenv("WAM_EVAL_GRAPHS") == "1" and not official and policy.mode != "oracle"
                and policy.backend == "eager" and policy.device.type == "cuda"):
            from .inference_graph import QueryGraphs
            self.query_graphs = QueryGraphs(policy)
        self.traces = {}

    def get_action_spec(self):
        return {"position": POSITION_DELTA, "rotation": ROTATION_AA, "gripper": GRIPPER_CLOSE_POS}

    def get_observation_spec(self):
        return {"agentview": IMAGE_RGB, "wrist": IMAGE_RGB, "language": LANGUAGE, "state": STATE_EEF_POS_AA_GRIP}

    async def on_episode_start(self, config, ctx):
        await super().on_episode_start(config, ctx)
        task = config["task"]
        key = (task["suite"], task["task_id"], task["episode_idx"])
        self.sessions[ctx.session_id] = key
        self.traces[key] = []
        if not self.official and self.max_batch_size == 1:
            self.policy.reset_episode(key[-1])

    def predict(self, obs, ctx):
        return self.predict_batch([obs], [ctx])[0]

    def predict_batch(self, obs_batch, ctx_batch):
        if self.started is None:
            self.started = time.monotonic()
        inputs, traces = [], []
        for obs, ctx in zip(obs_batch, ctx_batch):
            trace = self.traces[self.sessions[ctx.session_id]]
            if obs["physical_step"] != self.chunk_size * len(trace):
                raise ValueError("Prediction did not occur at a replanning boundary")
            views = obs["images"]
            image = format_views((views["agentview"], views["wrist"]))
            inputs.append((image, obs["states"], obs["task_description"], float(obs["contact_delta"])))
            traces.append(trace)
        if self.query_graphs is not None:
            outputs = [self.query_graphs.predict(*query) for query in inputs]
        elif self.max_batch_size > 1:
            from .batched import predict_many
            history = [tr[-1]["forecast"] if tr else None for tr in traces]
            outputs = predict_many(self.policy, inputs, self.official, history=history)
        else:
            (img, state, instruction, delta), = inputs
            if self.official:
                outputs = [(self.policy(img, state, instruction), {})]
            else:
                outputs = [self.policy.infer_with_telemetry(
                    img, state, instruction, contact_delta=delta, sync_timing=False)]
        self.calls += 1
        self.requests += len(inputs)
        if self.calls in (1, 10) or self.calls % 100 == 0:
            elapsed = max(1e-6, time.monotonic() - self.started)
            print(f"harness gpu={os.getenv('CUDA_VISIBLE_DEVICES')} calls={self.calls} requests={self.requests} "
                  f"mean_batch={self.requests / self.calls:.2f} chunks_per_s={self.requests / elapsed:.2f}", flush=True)
        return [self._record(obs, trace, raw, telemetry)
                for obs, trace, (raw, telemetry) in zip(obs_batch, traces, outputs)]

    def _record(self, obs, trace, raw, telemetry):
        step, delta = obs["physical_step"], obs["contact_delta"]
        cmd = to_libero_actions(raw)
        horizon = 32 if self.official else self.policy.action_horizon
        if cmd.shape != (horizon, 7) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid action chunk, expected ({horizon}, 7)")
        if "anticipation" in telemetry:
            telemetry["forecast"] = forecast(cmd, trace[-1]["forecast"] if trace else None)
        trace.append(dict(physical_step=step, contact_delta=round(delta, 5),
                          gripper_cmd=float(cmd[0, -1]), **telemetry))
        return {"actions": cmd}


def run_client(url, prefix, suite, task_id, args):
    """One task shard owns its simulator, RNG, ordered initial states and SQLite recording."""
    set_image_format("raw")
    limit = args.max_steps or MAX_STEPS[suite]
    params = dict(suite=suite, task_id=task_id, seed=args.seed, prefix=prefix, fast_render=getattr(args, "fast_render", False),
                  max_steps=limit, videos=args.videos, video_root=str(Path(args.out) / "videos"))
    config = {
        "server": {"timeout": 1200 if os.getenv("WAM_EVAL_GRAPHS") == "1" else 120},
        "benchmarks": [{
            "benchmark": "loopskip.wam.harness:WAMBenchmark", "mode": "sync",
            "subname": f"{suite}_task{task_id:02d}", "params": params,
            "episodes_per_task": args.trials, "max_steps": limit,
            "recording": {"record_step": True, "record_video": False},
        }],
    }
    root = Path(os.environ.get("WAM_HARNESS_RECORDINGS", "outputs/wam_runs/harness"))
    path = root / Path(args.out).name / suite / f"task{task_id:02d}"
    eval_id = uuid.uuid4().hex
    print(f"vla_eval {path} eval_id={eval_id} trials={args.trials}", flush=True)
    result, = run(config, server_url=url, docker=False, output_dir=str(path), eval_id=eval_id)
    return result, path, eval_id, limit


def unpack_task(server, suite, task_id, args, recorded):
    result, path, eval_id, limit = recorded
    task, = result["tasks"]
    rows = sorted(task["episodes"], key=lambda row: row["episode_id"])
    if [row["episode_id"] for row in rows] != list(range(args.trials)) or task.get("num_errors"):
        raise RuntimeError(f"Incomplete harness run {eval_id} in {path}")
    episodes = []
    for idx, row in enumerate(rows):
        steps = row["steps"]
        trace = server.traces.pop((suite, task_id, idx))
        if (row.get("failure_reason") or not 1 <= steps <= limit or
                [r["physical_step"] for r in trace] != list(range(0, steps, server.chunk_size))):
            raise RuntimeError(f"Invalid episode {idx} in {eval_id}")
        episodes.append(dict(episode=idx, seed=args.seed, steps=steps, trace=trace, **row["metrics"]))
    provenance = dict(task_name=episodes[0]["task_name"], framework="vla-evaluation-harness", version=result["harness_version"],
                      eval_id=eval_id, recording=str(path), mode="sync",
                      envs_per_gpu=getattr(args, "envs_per_gpu", 1), max_batch_size=server.max_batch_size,
                      fast_render=getattr(args, "fast_render", False),
                      reused_render_assets=os.getenv("WAM_REUSE_ASSETS") == "1",
                      timing="single_graph" if server.query_graphs else
                             "batch_wall" if server.max_batch_size > 1 else "single")
    return task["task"], episodes, provenance


def evaluate_task(policy, suite, task_id, args):
    set_image_format("raw")
    server = WAMServer(policy, args.official)
    with serve_background(server) as handle:
        recorded = run_client(handle.url, server.chunk_size, suite, task_id, args)
    return unpack_task(server, suite, task_id, args, recorded)


def parallel_tasks(policy, args, queue, pool):
    """Serve CPU simulation processes from one GPU, drawing tasks across suites dynamically."""
    set_image_format("raw")
    graph = (os.getenv("WAM_EVAL_GRAPHS") == "1" and not args.official and policy.mode != "oracle")
    size = 1 if graph else min(args.envs_per_gpu, args.max_batch_size)
    server = WAMServer(policy, args.official, size, args.batch_wait_ms)
    with serve_background(server) as handle:
        pending, exhausted = {}, False
        while True:
            while not exhausted and len(pending) < args.envs_per_gpu:
                item = queue.get()
                if item is None:
                    exhausted = True
                    break
                fut = pool.submit(run_client, handle.url, server.chunk_size, *item, args)
                pending[fut] = item
            if not pending:
                return
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                suite, task_id = pending.pop(fut)
                yield suite, task_id, unpack_task(server, suite, task_id, args, fut.result())
