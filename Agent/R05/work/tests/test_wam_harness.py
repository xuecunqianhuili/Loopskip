"""Real local harness runner, websocket and recording with a miniature environment."""
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("vla_eval", reason="Run with scripts/wam_libero/harness_env.sh sourced")
from loopskip.wam.eval_libero import compatible_task, format_observation, run_task
from loopskip.wam.harness import WAMBenchmark


def obs_at(step):
    image = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
    return dict(agentview_image=image, robot0_eye_in_hand_image=np.flip(image, axis=1),
                robot0_eef_pos=np.array([.2, .3, .4]), robot0_eef_quat=np.array([.1, .0, .0, .995]),
                robot0_gripper_qpos=np.array([.01 * step, .0]))


@pytest.mark.parametrize("official,prefix", [(False, 8), (True, 10)])
def test_sync_harness(monkeypatch, tmp_path, official, prefix):
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1")
    monkeypatch.setenv("WAM_HARNESS_RECORDINGS", str(tmp_path / "recordings"))
    action_log, resets = [], []
    horizon = 32 if official else 8

    class Env:
        def step(self, act):
            action_log[-1].append(act)
            step = len(action_log[-1])
            return obs_at(step), 0., step == prefix + 1, {}

        def close(self):
            pass

    def reset(self, task):
        self.episode, self.task_name = task["episode_idx"], "pick_up"
        self.actions, self.frames, self.initial_hash = [], [], str(self.episode) * 64
        self._env = Env()
        action_log.append([])
        self.prev_grip = obs_at(0)["robot0_gripper_qpos"]
        return obs_at(0)

    monkeypatch.setattr(WAMBenchmark, "reset", reset)
    monkeypatch.setattr(WAMBenchmark, "get_tasks",
                        lambda self: [dict(name="pick up", suite=self.suite, task_id=2)])

    class Policy:
        action_horizon, exec_prefix = horizon, prefix

        def reset_episode(self, idx):
            resets.append(idx)

        def __call__(self, img, state, lang):
            i = len(action_log[-1])
            ref, ref_state = format_observation(obs_at(i))
            assert (img == ref).all() and np.array_equal(state, ref_state) and lang == "pick up"
            cmd = np.zeros((horizon, 7), np.float32)
            cmd[:, 0] = np.arange(horizon) + i
            cmd[:, -1] = .5  # sign(0) must stay zero
            return cmd

        def infer_with_telemetry(self, *inputs, contact_delta, sync_timing):
            assert contact_delta == pytest.approx(.01 if action_log[-1] else 0.)
            return self(*inputs), dict(action_gears=[0, 0], action_depths=[4, 4], video_depth=12,
                                       video_mode="fast12", video_gate_used=True, vae_ms=1., video_prefill_ms=2.,
                                       router_ms=.5, action_denoise_ms=3., total_ms=6.5)

    args = SimpleNamespace(official=official, seed=42, trials=2, max_steps=20, out=str(tmp_path / "run"),
                           videos=0, run_config={"horizon": horizon})
    result = run_task(Policy(), "libero_spatial", 2, args)
    assert result["successes"] == 2 and resets == ([] if official else [0, 1])
    assert compatible_task(args, "libero_spatial", 2, result)
    assert not compatible_task(args, "libero_spatial", 2, dict(result, seed=1))
    for ep, commands in zip(result["episodes"], action_log):
        assert [r["physical_step"] for r in ep["trace"]] == [0, prefix]
        assert [a[0] for a in commands] == list(range(prefix + 1))
        assert all(a[-1] == 0 for a in commands)
    if not official:
        assert result["gear_histogram"] == [8] + [0] * 6
    db, = tmp_path.rglob("*.sqlite")
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM step_rows").fetchone()[0] == (prefix + 1) * 2
        rows = conn.execute("SELECT metrics FROM episode_results ORDER BY episode_id").fetchall()
    assert [json.loads(r[0])["success"] for r in rows] == [True, True]
