"""B1 bridge to the pinned GR1 tabletop client. No policy dependencies here."""

from pathlib import Path
import hashlib
import json
import os
import random
import runpy

OUT = Path(__file__).resolve().parents[1]
OFF = OUT.parents[1] / "third_git/LoopedWAM"
TASKS = list(runpy.run_path(str(OFF / "src/loopedwam/data/robocasa_gr1.py"))["GR1_ENV_NAMES"])
PARTS = {
    "left": "left_arm",
    "right": "right_arm",
    "left_gripper": "left_hand",
    "right_gripper": "right_hand",
    "torso": "waist",
}


def _client():
    from resources import egl

    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    ordinal = os.environ["MUJOCO_EGL_DEVICE_ID"]
    if os.environ["MUJOCO_GL"] != "egl" or egl().get(gpu) != int(ordinal):
        raise RuntimeError("EGL device UUID mismatch")
    # binding_utils compares the decimal ordinal to the CUDA UUID as a substring.
    # Mirror R11/src/devices.py:rendering, restoring it before any GL context is made.
    del os.environ["MUJOCO_EGL_DEVICE_ID"]
    try:
        import robosuite.utils.binding_utils
    finally:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = ordinal
    from robosuite.utils.mjcf_utils import CustomMaterial

    # v1.5.1 embeds an absolute path for optional RGBA textures (mjcf_utils.py:227).
    # Redirect only the literal in memory. No changes to the verified source tree.
    func = CustomMaterial.__init__
    scratch = str(OUT / "tmp/gr1" / str(os.getpid()) / "robosuite_temp_tex")
    func.__code__ = func.__code__.replace(
        co_consts=tuple(scratch if c == "/tmp/robosuite_temp_tex" else c for c in func.__code__.co_consts)
    )
    import sim_client

    if Path(sim_client.__file__).resolve() != OFF / "experiments/robocasa_gr1/sim_client.py":
        raise RuntimeError("not the pinned GR1 sim_client")
    return sim_client


def _frame_evidence(gym_env, obs):
    import numpy as np
    import cv2

    def desc(a):
        return dict(
            dtype=str(a.dtype),
            shape=list(a.shape),
            min=float(a.min()),
            max=float(a.max()),
            sha256=hashlib.sha256(a.tobytes()).hexdigest(),
        )

    # The native wrapper caches the upright RGB camera image before crop and pad.
    rgb = gym_env.render_cache
    if rgb.dtype != np.uint8 or rgb.shape != (800, 1280, 3):
        raise RuntimeError(f"wrong ego camera {rgb.shape} {rgb.dtype}")
    crop = rgb[310:770, 110:1130]
    # Match the upstream positional cv2 calls, including their argument binding.
    resized = cv2.resize(crop, (720, 480), cv2.INTER_AREA)
    padded = np.pad(resized, ((120, 120), (0, 0), (0, 0)))
    image = cv2.resize(padded, (256, 256), cv2.INTER_AREA)
    actual = obs["video.ego_view_bg_crop_pad_res256_freq20"][0, -1]
    if actual.shape != image.shape or actual.tobytes() != image.tobytes():
        raise RuntimeError("crop/pad/resize differs from native output")
    return dict(
        ego_upright=desc(rgb),
        cropped=desc(crop),
        resized=desc(resized),
        padded=desc(padded),
        latest_rgb=desc(actual),
    )


def run(task, count, plan, commit, start=0, audit=None):
    """Run the official seed-0 reset sequence. count is the exclusive end trial."""
    if task not in TASKS or not (0 <= start <= count <= 50):
        raise ValueError((task, start, count))
    if start == count:
        return
    client = _client()
    sim = client.sim
    np = client.np
    random.seed(0)
    np.random.seed(0)
    config = sim.SimulationConfig(
        env_name=task,
        n_episodes=count,
        n_envs=1,
        video=sim.VideoConfig(video_dir=None),
        multistep=sim.MultiStepConfig(n_action_steps=12, max_episode_steps=720),
    )

    class LocalTransport:
        """Keep PolicyClient.step including its payload and return validation verbatim."""

        def predict_action(self, message):
            payload = message["payload"]
            if payload["n_action_steps"] != 12:
                raise RuntimeError("wrong execution horizon")
            obs = payload["observation"]
            response = plan(i, obs, obs[client.TEXT_KEY][0], info)
            return {"ok": True, "data": response}

    proxy = client.PolicyClient.__new__(client.PolicyClient)
    proxy.client = LocalTransport()
    proxy.n_action_steps = 12
    proxy.calls = 0
    harness = client.SeededSimulation(proxy, 0)
    env = harness.setup_environment(config)
    try:
        # GrootRoboCasaEnv.reset calls np.random.seed(seed) on the legacy RNG.
        # Supply 0 instead of None. The robosuite Generator(0) is seeded exactly
        # once by make_env and advances across resets, independently of actions.
        for i in range(count):
            obs, _ = env.reset(seed=0)
            if i < start:
                continue
            raw = env.envs[0].unwrapped.env
            if raw.seed != 0:
                raise RuntimeError(f"wrong scene stream {raw.seed}")
            rng = json.dumps(raw.rng.bit_generator.state, sort_keys=True)
            h = hashlib.sha256()
            for a in (raw.sim.get_state().flatten(), raw.sim.data.ctrl):
                h.update(np.ascontiguousarray(a).tobytes())
            cc = raw.robots[0].composite_controller
            slices = {part: list(map(int, bounds)) for part, bounds in cc._action_split_indexes.items()}
            if set(slices) != set(PARTS) or sorted(k for a, b in slices.values() for k in range(a, b)) != list(
                range(29)
            ):
                raise RuntimeError(f"bad control slices {slices}")
            for part, ctrl in cc.part_controllers.items():
                if part.endswith("_gripper"):
                    if ctrl.use_action_scaling or cc.grippers[part].dof != 6:
                        raise ValueError(f"wrong Fourier hand controller for {part}")
                elif ctrl.input_type != "absolute":
                    raise ValueError(f"expected absolute joint position for {part}")
            frame = _frame_evidence(env.envs[0].unwrapped, obs)
            # A failed raw camera audit must still allow collection of both closed-loop traces.
            # Bind every original frame to its own request before policy execution.
            audit_dir = os.getenv("R13_RENDER_AUDIT")
            first_frame = frame.copy()
            if audit_dir:
                del first_frame["ego_upright"]
            info = dict(
                scene_seed=0,
                ordinal=i,
                initial_id=h.hexdigest(),
                rng_sha256=hashlib.sha256(rng.encode()).hexdigest(),
                control_slices=slices,
                frame_evidence=first_frame,
            )
            native_step = raw.step
            steps = 0
            success = False

            def traced_step(command):
                nonlocal steps, success, k
                actual = np.ascontiguousarray(command).copy()
                if actual.shape != (29,) or actual.dtype != np.float64:
                    raise ValueError(f"unexpected command {actual.shape} {actual.dtype}")
                expected = np.empty_like(actual)
                for part, (lo, hi) in slices.items():
                    expected[lo:hi] = actions["action." + PARTS[part]][0, k]
                if actual.tobytes() != expected.tobytes():
                    raise ValueError(f"control differs at {i}:{steps}")
                result = native_step(command)
                for part, (lo, hi) in slices.items():
                    ctrl = cc.part_controllers[part]
                    if part.endswith("_gripper"):
                        goal = ctrl.goal_qvel
                        target = actual[lo:hi][[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]]
                    else:
                        goal = ctrl.goal_qpos
                        target = actual[lo:hi]
                    if np.asarray(goal).tobytes() != target.tobytes():
                        raise RuntimeError(f"raw {part} controller target mismatch at {i}:{steps}")
                # gymnasium_basic.py:248 defines success as the individual reward > 0.
                success |= bool(result[1] > 0)
                steps += 1
                k += 1
                if audit is not None:
                    audit(i, actual)
                return result

            raw.step = traced_step
            try:
                while True:
                    if audit_dir:
                        from resources import atomic

                        audit_file = Path(audit_dir) / f"{steps:04d}.json"
                        snapshot = frame if not steps else _frame_evidence(env.envs[0].unwrapped, obs)
                        data = dict(
                            task=task, trial=i, control=steps, frame=snapshot, initial_id=info["initial_id"]
                        )
                        digest = hashlib.sha256(
                            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
                        ).hexdigest()
                        if audit_file.exists():
                            if json.loads(audit_file.read_text())["sha256"] != digest:
                                raise RuntimeError("render replay mismatch")
                        else:
                            atomic(audit_file, dict(data=data, sha256=digest))
                    actions = harness._get_actions_from_model(obs)
                    k = 0
                    obs, _, terminated, truncated, details = env.step(actions)
                    if not 1 <= k <= 12 or steps > 720:
                        raise RuntimeError(f"invalid control count {k}/{steps}")
                    if bool(np.any(details["rewards"][0] > 0)) and not success:
                        raise RuntimeError("inconsistent native reward history")
                    if terminated[0] or truncated[0]:
                        break
            finally:
                raw.step = native_step
            if json.dumps(raw.rng.bit_generator.state, sort_keys=True) != rng:
                raise RuntimeError("robosuite RNG changed during control, cannot use reset-only resume")
            termination = "horizon" if steps == 720 else ("truncated" if truncated[0] else "terminated")
            commit(i, success, steps, termination)
    finally:
        env.close()
