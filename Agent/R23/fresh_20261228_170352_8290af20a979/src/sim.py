"""R23 thin adapter for the pinned and LoopedWAM-patched RoboTwin evaluator.

One environment per process. A fresh episode contains an expert check and a
second setup. Only the original task object calls physics or evaluates success.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import yaml

from sim_render import bind_renderer, check_device

WORK = Path(os.environ["WORK"]).resolve()
RUN = os.environ["RUN_ID"]
ROOT = WORK / "deps" / "RoboTwin"
TASK_LIMITS = yaml.safe_load((ROOT / "task_config/_eval_step_limit.yml").read_text())
assert len(TASK_LIMITS) == 50 and Path(__file__).resolve().parent == WORK / "src"
_renderer = None
_task = None
_busy = False
_count = 0
_defaults = None


class Rejected(Exception):
    """The candidate failed the original expert or stability checks."""


def _json(obj):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, default=convert, sort_keys=True)


def _write(path, obj):
    with path.open("x") as f:
        f.write(_json(obj) + "\n")


def _sha(value):
    if isinstance(value, np.ndarray):
        return hashlib.sha256(value.tobytes()).hexdigest()
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _state(env):
    rb = env.robot
    return np.asarray(rb.get_left_arm_jointState() + rb.get_right_arm_jointState())


def _scene(env):
    actors = []
    for actor in env.scene.get_all_actors():
        pose = actor.get_pose()
        actors.append((actor.get_name(), pose.p.tolist(), pose.q.tolist()))
    return dict(actors=actors, qpos=_state(env).tolist(),
                articulation_qpos=env.robot.left_entity.get_qpos().tolist(),
                domain=env.info, table_z_bias=env.table_z_bias,
                crazy_random_light=bool(env.crazy_random_light))


def _config(task, setting, official):
    config = {"clean":"demo_clean", "randomized":"demo_randomized"}[setting]
    args = yaml.safe_load((ROOT / f"task_config/{config}.yml").read_text())
    assert args["embodiment"] == ["aloha-agilex"] and args["render_freq"] == 0
    files = yaml.safe_load((ROOT / "task_config/_embodiment_config.yml").read_text())
    arm_dir = files[args["embodiment"][0]]["file_path"]
    camera = official.get_camera_config(args["camera"]["head_camera_type"])
    args.update(task_name=task, task_config=config, policy_name="loopedwam_policy",
                left_robot_file=arm_dir, right_robot_file=arm_dir, dual_arm_embodied=True,
                left_embodiment_config=official.get_embodiment_config(arm_dir),
                right_embodiment_config=official.get_embodiment_config(arm_dir),
                head_camera_h=camera["h"], head_camera_w=camera["w"],
                eval_video_log=False, eval_mode=True)
    return args


def _modules():
    paths = {}
    for name, module in list(sys.modules.items()):
        if name.split(".",1)[0] not in {"script", "envs", "generate_episode_instructions",
                                       "sapien", "torch", "curobo", "mplib", "toppra", "sim", "sim_render"}:
            continue
        filename = getattr(module, "__file__", None)
        if filename:
            filename = Path(filename).resolve()
            if name.split(".",1)[0] in {"script", "envs", "generate_episode_instructions"}:
                if not filename.is_relative_to(ROOT):
                    raise ImportError(f"Non-official module {name} from {filename}")
            paths[name] = str(filename)
    return paths


def _load(task):
    global _renderer, _task, _defaults
    sys.path[:0] = [s for s in (str(ROOT), str(ROOT / "description/utils")) if s not in sys.path]
    from script import eval_policy as official
    from envs._base_task import Base_Task
    if _renderer is None:
        _renderer = bind_renderer()
    if _task is None or _task.__class__.__name__ != task:
        previous = _task
        _task = official.class_decorator(task)
        if previous is not None and hasattr(previous, "robot"):
            # All official tasks use the identical Aloha embodiment. RoboTwin's
            # load_robot rebinds the robot to the new scene using Robot.reset.
            _task.robot = previous.robot
    if _defaults is None:
        _defaults = copy.deepcopy(Base_Task.get_cluttered_table.__defaults__)
    # The author uses mutable x/y bounds, modified in place by table_xy_bias.
    # A new candidate starts with the defaults of a fresh official process.
    Base_Task.get_cluttered_table.__defaults__ = copy.deepcopy(_defaults)
    _task.suc = _task.test_num = 0
    return official, _task


class Episode:
    def __init__(self, row, record_dir):
        global _busy
        if _busy:
            raise RuntimeError("A previous environment is still active in this process")
        self.row = dict(row)
        self.task, self.setting, self.seed = row["task"], row["setting"], int(row["seed"])
        if (row.get("run_id", RUN) != RUN or self.task not in TASK_LIMITS or
            self.setting not in {"clean", "randomized"} or not 0 <= self.seed < 2**32):
            raise ValueError(row)
        self.key = row.get("key", f"{self.task}:{self.setting}:{self.seed}")
        self.folder = Path(record_dir).resolve()
        if not self.folder.is_relative_to(WORK):
            raise ValueError(self.folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.t0, self.started = time.monotonic(), time.time()
        self.plans, self.closed, self.env = 0, False, None
        self.cwd = Path.cwd()
        self._event("candidate", row=self.row)
        os.chdir(ROOT)
        _busy = True
        try:
            self._setup()
        except BaseException as exc:
            self._event("rejected" if isinstance(exc, Rejected) else "error",
                        reason=str(exc), traceback=traceback.format_exc())
            self.close()
            raise

    def _event(self, event, **kwargs):
        data = dict(run_id=RUN, key=self.key, pid=os.getpid(), event=event,
                    ts=time.time(), elapsed_s=time.monotonic()-self.t0, **kwargs)
        with (self.folder / "sim_events.jsonl").open("a") as f:
            f.write(_json(data) + "\n")
        print("SIM", event, self.key, round(data["elapsed_s"], 3), flush=True)

    def _setup(self):
        official, env = _load(self.task)
        self.env = env
        args = _config(self.task, self.setting, official)
        _write(self.folder / "sim_config.json", args)
        setup = dict(now_ep_num=int(self.row.get("episode_index", 0)),
                     seed=self.seed, is_test=True, **args)
        self._event("expert_setup")
        try:
            env.setup_demo(**setup)
            self.render = check_device(env.scene)
            self._event("expert_play", render=self.render)
            info = env.play_once()
            env.close_env()
            self._event("expert_end", plan_success=bool(env.plan_success))
            if not env.plan_success or not env.check_success():
                raise Rejected("expert planning failed" if not env.plan_success else "expert check_success false")
            self._event("rollout_setup")
            env.setup_demo(**setup)
        except official.UnStableError as exc:
            raise Rejected(f"{exc}") from exc
        # Infrastructure exceptions propagate to the scheduler and retain
        # the original key. They never cause a different seed to be drawn.
        if env.eval_success or env.take_action_cnt or env.get_instruction() is not None:
            raise RuntimeError("Environment was not cleared by setup_demo")
        if env.step_lim != TASK_LIMITS[self.task]:
            raise RuntimeError("Task step limit changed")
        self.render = check_device(env.scene)
        # RoboTwin seeds NumPy and Torch in setup_demo; it leaves the Python
        # RNG unseeded. Isolate the author's shuffles and choices per scene.
        random.seed(self.seed)
        results = official.generate_episode_descriptions(self.task, [info["info"]], 100)
        instruction = np.random.choice(results[0]["unseen"])
        env.set_instruction(instruction=instruction)
        self.instruction = str(env.get_instruction())
        if not self.instruction or self.row.get("instruction", self.instruction) != self.instruction:
            raise ValueError(f"Instruction mismatch, got {self.instruction!r}")
        scene = _scene(env)
        self.scene_hash = _sha(scene)
        self.step_limit = int(env.step_lim)
        self.setup_s = time.monotonic() - self.t0
        _write(self.folder / "sim_modules.json", _modules())
        _write(self.folder / "sim_scene.json",
               dict(run_id=RUN, key=self.key, seed=self.seed, step_limit=self.step_limit,
                    task=self.task, setting=self.setting, instruction=self.instruction,
                    instruction_type="unseen", python_random_seed=self.seed,
                    expert_info=info["info"], scene_sha256=self.scene_hash, scene=scene,
                    render=self.render, setup_s=self.setup_s))
        self._event("rollout_ready", instruction=self.instruction, step_limit=self.step_limit,
                    render=self.render, scene_sha256=self.scene_hash)

    def obs(self):
        env = self.env
        if self.closed or env.eval_success or env.take_action_cnt >= env.step_lim:
            raise RuntimeError("Observation requested outside an active rollout")
        if self.plans * 24 != env.take_action_cnt:
            raise RuntimeError("Observation requested before the action queue was consumed")
        started = time.monotonic()
        raw = env.get_obs()
        cameras = raw["observation"]
        obs = {name: np.ascontiguousarray(cameras[name + "_camera"]["rgb"])
               for name in ("head", "left", "right")}
        for name, rgb in obs.items():
            if rgb.shape != (240, 320, 3) or rgb.dtype != np.uint8:
                raise RuntimeError(f"Invalid native RGB from {name}: {rgb.shape} {rgb.dtype}")
        joints = raw["joint_action"]
        state = np.asarray(joints["vector"])
        expected = np.r_[joints["left_arm"], joints["left_gripper"],
                         joints["right_arm"], joints["right_gripper"]]
        if state.shape != (14,) or not np.array_equal(state, expected):
            raise RuntimeError("Invalid robot state order")
        obs["state"] = state.astype(np.float32)
        obs["instruction"] = str(env.get_instruction())
        if obs["instruction"] != self.instruction:
            raise RuntimeError("Instruction changed during the episode")
        camera_params = {name: {k: v for k, v in cameras[name + "_camera"].items() if k != "rgb"}
                         for name in ("head", "left", "right")}
        hashes = {k: _sha(v) for k, v in obs.items() if k != "instruction"}
        if not self.plans:
            self.initial = dict(scene_sha256=self.scene_hash, camera_sha256=_sha(camera_params),
                                hashes=hashes)
            _write(self.folder / "sim_cameras.json", camera_params)
            ref = self.row.get("initial")
            if ref is not None:
                self._event("initial_comparison", reference=ref, actual=self.initial,
                            exact=(ref == self.initial))
        record = dict(run_id=RUN, key=self.key, ts=time.time(), plan=self.plans,
                      step=env.take_action_cnt, instruction=self.instruction, hashes=hashes,
                      camera_sha256=_sha(camera_params), state=state, obs_s=time.monotonic()-started)
        with (self.folder / "sim_obs.jsonl").open("a") as f:
            f.write(_json(record) + "\n")
        self.plans += 1
        return obs

    def step(self, qpos):
        env = self.env
        if (self.closed or env.eval_success or env.take_action_cnt >= env.step_lim or
                env.take_action_cnt >= self.plans * 24):
            raise RuntimeError("No active command expected")
        action = np.asarray(qpos)
        if action.shape != (14,) or not np.all(np.isfinite(action)):
            raise ValueError("Expected one finite 14-D qpos command")
        idx = int(env.take_action_cnt)
        before = _state(env)
        ts = time.time()
        env.take_action(action, action_type="qpos")
        if env.take_action_cnt != idx + 1:
            raise RuntimeError("Native control did not advance exactly once")
        done = bool(env.eval_success or env.take_action_cnt == env.step_lim)
        record = dict(run_id=RUN, key=self.key, plan=self.plans-1, offset=idx%24, step=idx+1,
                      ts=ts, end_ts=time.time(), qpos=action, before=before, after=_state(env),
                      articulation_qpos=env.robot.left_entity.get_qpos(),
                      success=bool(env.eval_success), done=done)
        with (self.folder / "sim_steps.jsonl").open("a") as f:
            f.write(_json(record) + "\n")
        if done:
            self.finished = time.time()
            self._event("native_terminal", **self.result())
        return done

    def result(self):
        env = self.env
        if not hasattr(self, "finished") or not self.plans or not env.take_action_cnt:
            raise RuntimeError("No native terminal has been reached")
        return dict(task=self.task, setting=self.setting, seed=self.seed,
                    instruction=self.instruction, steps=int(env.take_action_cnt),
                    step_limit=self.step_limit, success=bool(env.eval_success),
                    termination="eval_success" if env.eval_success else "step_limit",
                    plans=self.plans, wall_s=self.finished-self.started, setup_s=self.setup_s,
                    render=self.render, initial=self.initial,
                    sim_start=self.started, sim_end=self.finished)

    def close(self):
        global _busy, _count
        if self.closed:
            return
        self.closed = True
        try:
            if self.env is not None:
                _count += 1
                self.env.close_env(clear_cache=(_count + 1) % 5 == 0)
            self._event("closed")
        finally:
            os.chdir(self.cwd)
            _busy = False


def env_factory(row, record_dir):
    return Episode(row, record_dir)


def prepare(row, record_dir):
    """Screen one candidate and record its first native observation; no policy."""
    try:
        env = env_factory(row, record_dir)
    except Rejected:
        return None
    try:
        first = env.obs()
        np.savez(env.folder / "sim_initial.npz", **first)
        output = dict(row, run_id=RUN, key=env.key, instruction=env.instruction,
                      step_limit=env.step_limit, initial=env.initial)
        _write(env.folder / "sim_accepted.json", output)
        return output
    finally:
        env.close()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--task", required=True, choices=TASK_LIMITS)
    p.add_argument("--setting", required=True, choices=["clean", "randomized"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--record-dir", type=Path, required=True)
    p.add_argument("--key")
    args = p.parse_args()
    if args.run_id != RUN or args.work.resolve() != WORK:
        p.error("Wrong R23 run")
    row = dict(task=args.task, setting=args.setting, seed=args.seed, run_id=RUN)
    if args.key is not None:
        row["key"] = args.key
    accepted = prepare(row, args.record_dir)
    print(_json(accepted), flush=True)
    sys.exit(0 if accepted is not None else 2)
