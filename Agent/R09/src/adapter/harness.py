"""LoopedWAM's paired LIBERO protocol on vla-evaluation-harness (sync mode)."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import time
import os
import random
from pathlib import Path

import numpy as np
import torch

from .rendering import BoundaryCameras, EGLLease
from vla_eval.benchmarks.base import StepResult
from vla_eval.benchmarks.libero.benchmark import LIBEROBenchmark
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.specs import (
    GRIPPER_CLOSE_POS,
    IMAGE_RGB,
    LANGUAGE,
    POSITION_DELTA,
    ROTATION_AA,
    STATE_EEF_POS_AA_GRIP,
)

from .eval_libero import (
    NOOP,
    RESOLUTION,
    SETTLING_STEPS,
    action_diff_mse,
    camera_images,
    format_views,
    observation_state,
    to_libero_actions,
)


class WAMBenchmark(LIBEROBenchmark):
    """Keep the official raw pixels, seed, settling, gripper and physical-step limits."""

    def __init__(self, *, suite, task_id, seed, prefix, max_steps, videos, video_root, fast_render=False):
        super().__init__(
            suite=suite,
            seed=seed,
            num_steps_wait=SETTLING_STEPS,
            send_wrist_image=True,
            send_state=True,
            max_steps=max_steps,
        )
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
            map_location="cpu",
            weights_only=False,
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
                    bddl_file_name=str(
                        Path(get_libero_path("bddl_files")) / obj.problem_folder / obj.bddl_file
                    ),
                    camera_heights=RESOLUTION,
                    camera_widths=RESOLUTION,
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
        assert self._env.env.sim._render_context_offscreen.con.offSamples == 0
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
            "physical_step": step,
            "images": {"agentview": agent, "wrist": wrist},
            "states": observation_state(raw_obs),
            "task_description": task["name"],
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
        self._recorder.record_step(
            action=cmd,
            reward=float(reward),
            done=bool(done),
            success=bool(done),
            state=observation_state(obs),
        )
        return StepResult(obs=obs, reward=reward, done=bool(done), info=info)

    def get_step_result(self, step_result):
        if self.frames:
            import imageio.v2 as imageio

            path = (
                self.video_root
                / self.suite
                / (f"task{self.task_id:02d}_ep{self.episode:03d}_succ{int(step_result.done)}.mp4")
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimwrite(path, self.frames, fps=20)
        return {
            "task_name": self.task_name,
            "success": step_result.done,
            "initial_state_sha256": self.initial_hash,
            "action_sha256": hashlib.sha256(np.asarray(self.actions, dtype="<f4").tobytes()).hexdigest(),
            "jerk_2nd_mse": action_diff_mse(self.actions, 2),
            "jerk_3rd_mse": action_diff_mse(self.actions, 3),
        }


class WAMServer(PredictModelServer):
    """One resident policy per GPU, with isolated traces and action buffers per session."""

    def __init__(self, policy, batch_size=1, wait_ms=10):
        super().__init__(
            chunk_size=policy.exec_prefix,
            max_batch_size=batch_size,
            max_wait_time=wait_ms / 1000,
        )
        self.sessions = {}
        self.calls = self.requests = 0
        self.started = None
        self.policy = policy
        self.query_graphs = None
        assert os.environ.get("WAM_EVAL_GRAPHS") == "0"
        self.traces = {}

    def get_action_spec(self):
        return {"position": POSITION_DELTA, "rotation": ROTATION_AA, "gripper": GRIPPER_CLOSE_POS}

    def get_observation_spec(self):
        return {
            "agentview": IMAGE_RGB,
            "wrist": IMAGE_RGB,
            "language": LANGUAGE,
            "state": STATE_EEF_POS_AA_GRIP,
        }

    async def on_episode_start(self, config, ctx):
        await super().on_episode_start(config, ctx)
        task = config["task"]
        key = (task["suite"], task["task_id"], task["episode_idx"])
        self.sessions[ctx.session_id] = key
        self.traces[key] = []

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
        outputs = self.policy.predict_many(inputs, [self.sessions[c.session_id] for c in ctx_batch])
        self.calls += 1
        self.requests += len(inputs)
        if self.calls in (1, 10) or self.calls % 100 == 0:
            elapsed = max(1e-6, time.monotonic() - self.started)
            print(
                f"harness gpu={os.getenv('CUDA_VISIBLE_DEVICES')} calls={self.calls} requests={self.requests} "
                f"mean_batch={self.requests / self.calls:.2f} chunks_per_s={self.requests / elapsed:.2f}",
                flush=True,
            )
        return [
            self._record(obs, trace, raw, telemetry)
            for obs, trace, (raw, telemetry) in zip(obs_batch, traces, outputs)
        ]

    def _record(self, obs, trace, raw, telemetry):
        step, delta = obs["physical_step"], obs["contact_delta"]
        cmd = to_libero_actions(raw)
        horizon = self.policy.action_horizon
        if cmd.shape != (horizon, 7) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid action chunk, expected ({horizon}, 7)")
        trace.append(
            dict(
                rgb_sha256=hashlib.sha256(b"".join(np.ascontiguousarray(obs["images"][view]).tobytes()
                    for view in ("agentview","wrist"))).hexdigest(),
                physical_step=step, contact_delta=round(delta, 5), gripper_cmd=float(cmd[0, -1]), **telemetry
            )
        )
        return {"actions": cmd}
