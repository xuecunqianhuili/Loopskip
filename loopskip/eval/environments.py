from pathlib import Path

import numpy as np
import torch

from loopskip.data.chunks import vector
from loopskip.data.libero_datamodule import benchmark_module
from loopskip.upstream import ROOT


class Robomimic:
    def __init__(self, task, gpu, video, seed):
        import robosuite

        self.task = task
        meta = task["environment"]
        if robosuite.__version__ != meta["env_version"]:
            raise RuntimeError(f"Expected robosuite {meta['env_version']} for {task['file']}")
        kwargs = dict(meta["env_kwargs"])
        cameras = [name.removesuffix("_image") for name in task["cameras"]]
        if video and not cameras:
            cameras = ["sideview" if task["name"] == "tool_hang" else "agentview"]
        resolution = task.get("resolution", 256)
        kwargs.update(has_renderer=False, has_offscreen_renderer=bool(cameras), use_camera_obs=bool(cameras),
                      camera_names=cameras or ["agentview"], camera_heights=resolution, camera_widths=resolution,
                      render_gpu_device_id=gpu, ignore_done=True, hard_reset=False)
        self.front = cameras[0] + "_image" if cameras else None
        self.seed = seed
        self.env = robosuite.make(meta["env_name"], **kwargs)
        self.env.rng = np.random.default_rng(seed)

    def reset(self, episode):
        self.env.rng = np.random.default_rng(self.seed + episode)
        return self.env.reset()

    def observe(self, obs):
        obs_map = dict(obs)
        if "object-state" in obs:
            obs_map["object"] = obs["object-state"]
        state = vector(obs_map, self.task)
        return state, [obs[name][::-1] for name in self.task["cameras"]]

    def frame(self, obs):
        return obs[self.front][::-1]

    def step(self, action):
        obs, _, _, _ = self.env.step(action)
        return obs, bool(self.env._check_success())


class Libero:
    def __init__(self, task, gpu, video, seed):
        import robosuite

        if robosuite.__version__ != "1.4.0":
            raise RuntimeError("Use the LIBERO environment with robosuite==1.4.0")
        benchmark = benchmark_module().get_benchmark(task["suite"])()
        from libero.libero.envs import OffScreenRenderEnv

        index = task["index"]
        spec = benchmark.get_task(index)
        if spec.language != task["language"]:
            raise ValueError("LIBERO language mismatch")
        path = ROOT / "simulator/LIBERO/libero/libero/init_files" / spec.problem_folder / spec.init_states_file
        self.states = torch.load(Path(path), map_location="cpu", weights_only=False)
        self.neutral = [0.] * (len(task["action"]["min"]) - 1) + [-1.]
        self.env = OffScreenRenderEnv(bddl_file_name=benchmark.get_task_bddl_file_path(index),
                                      camera_heights=task["resolution"], camera_widths=task["resolution"],
                                      render_gpu_device_id=gpu)
        self.env.seed(seed)

    def reset(self, episode):
        if episode >= len(self.states):
            raise ValueError("Too many episodes for the official initial states")
        self.env.reset()
        obs = self.env.set_init_state(self.states[episode])
        for _ in range(10):
            obs, _, _, _ = self.env.step(self.neutral)
        return obs

    def observe(self, obs):
        from robosuite.utils.transform_utils import quat2axisangle

        state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),
                                obs["robot0_gripper_qpos"]])
        return state, [obs["agentview_image"], obs["robot0_eye_in_hand_image"]]

    def frame(self, obs):
        return obs["agentview_image"][::-1]

    def step(self, action):
        obs, _, _, _ = self.env.step(action)
        return obs, bool(self.env.check_success())
