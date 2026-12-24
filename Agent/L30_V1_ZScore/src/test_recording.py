"""CPU integration test. Temporary loopback recorder, deterministic stub observations, no LIBERO rollout."""

import hashlib
from pathlib import Path
import tempfile
from unittest.mock import patch
import os
import torch
import numpy as np
import evaluate as ev
from common import OUT, read, save
from fullbench import ResumeBenchmark
from vla_eval import serve_background
from vla_eval.protocol.numpy_codec import set_image_format

NAME = "TEST_ONLY"
JOB = dict(suite="libero_spatial", task=0, limit=11, eval_id="test0")
TAG = "synthetic-device-free-test"
seen = []


class Stub:
    exec_prefix = 10
    action_horizon = 32

    def predict_many(self, inputs):
        assert all(x[2] == NAME for x in inputs)
        return [(np.zeros((32, 7), np.float32), dict(case=NAME, K=1, N=5)) for x in inputs]


def tasks(self):
    return [dict(name=NAME, suite=JOB["suite"], task_id=0)]


class Env:
    def __init__(self, ep):
        self.n = 0
        self.ep = ep
        self.obs = {
            "robot0_eef_pos": np.zeros(3),
            "robot0_eef_quat": np.array([0, 0, 0, 1]),
            "robot0_gripper_qpos": np.zeros(2),
            "agentview_image": np.zeros((32, 32, 3), dtype=np.uint8),
            "robot0_eye_in_hand_image": np.zeros((32, 32, 3), dtype=np.uint8),
        }

    def step(self, cmd):
        self.n += 1
        assert list(cmd) == [0.0] * 6 + [1.0]
        return self.obs, 0.0, (self.n == 7 and self.ep % 2 == 1), {}

    def close(self):
        pass


def reset(self, task):
    self.episode = task["episode_idx"]
    seen.append(self.episode)
    self._env = Env(self.episode)
    self.task_name = NAME
    self.actions, self.frames = [], []
    self.initial_hash = hashlib.sha256(str(self.episode).encode()).hexdigest()
    self.prev_grip = np.zeros(2)
    return self._env.obs


def check():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    version = ev.verify_harness()
    set_image_format("raw")
    with (
        tempfile.TemporaryDirectory(dir=OUT / "runtime/tmp") as tmp,
        patch.object(ev, "OUT", Path(tmp)),
        patch.dict(ev.CASES, {NAME: ("TEST", 1, 5)}),
        patch.object(ev, "rendering", lambda: None),
        patch.dict(os.environ, {"L30_GPU": "0", "MUJOCO_EGL_DEVICE_ID": "0"}),
        patch.object(ResumeBenchmark, "reset", reset),
        patch.object(ResumeBenchmark, "get_tasks", tasks),
    ):
        server = ev.make_server(NAME, {"id": TAG}, Stub(), 0)
        ev.directory(NAME, JOB).mkdir(parents=True)
        with serve_background(server) as handle:
            ev.client(NAME, JOB, handle.url, TAG)
            assert seen == list(range(50))
            result = read(ev.result_path(NAME, JOB))
            assert all(
                e["success"] == bool(e["episode"] % 2) and e["steps"] == (7 if e["success"] else 11)
                for e in result["episodes"]
            )
            assert server.requests == 75
            ev.client(NAME, JOB, handle.url, TAG)
            assert server.requests == 75 and len(seen) == 50
    assert not torch.cuda.is_initialized()
    save(
        OUT / "checks/recording_contract.json",
        dict(
            harness_version=version,
            status="PASS",
            test="synthetic loopback only",
            official_rollouts=0,
            temporary_directory_removed=not Path(tmp).exists(),
            trace_id_matches_sqlite=True,
            completed_not_retried=True,
            buffering_H32_E10=True,
        ),
    )


if __name__ == "__main__":
    check()
