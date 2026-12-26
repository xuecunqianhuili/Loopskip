"""Read-only CPU integration tests for native B1 dispatch, cell ownership and command packing."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

BASE = Path(__file__).resolve().parents[1]
A = Path(os.environ["A"])
OUT = Path(os.environ["OUT"])
sys.path[:0] = [str(BASE), str(A / "src")]

import native_harness as harness
import policy13 as native_policy
import worker
from loopedwam.data.normalizer import MODES, load_normalizers
from loopedwam.data.text import DEFAULT_PROMPT, PromptEncoder
from loopedwam.models.donors import expert_configs
from loopedwam.models.wan_video_dit import WanVideoDiT
from loopedwam.models.action_dit import ActionDiT
from loopedwam.models.loopedwam import LoopedWAM
from loopedwam.models.elastic import LoopedWAME

torch.set_num_threads(1)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def gr1_input():
    """One pinned RGB/state demonstration and the simulator's actual control slice mapping."""
    spec = importlib.util.spec_from_file_location("gr1_source", OUT / "robocasa_gr1/src/domain_data.py")
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    ds = source.Dataset()
    row = ds.read(0, 0)
    text = ds.prompts[row["prompt_id"]].removeprefix(DEFAULT_PROMPT.format(task=""))
    assert text.startswith("unlocked_waist: ")
    obs = {"video.ego_view": row["image"][None, None], native_policy.TEXT: [text]}
    cursor = 0
    for group, size in native_policy.GR1_GROUPS:
        obs["state." + group] = row["state"][None, None, cursor:cursor + size].astype(np.float64)
        cursor += size
    meta = worker.load(next((A / "plans/gr1").glob("e88*/selftest/000-000.json")))
    return obs, text, meta


def twin_input():
    """Real unscored clean-scene request from the R13A simulator."""
    source = next((A / "checks/twin_initial/adjust_bottle/clean").glob("*/input.npz"))
    record = json.loads(source.with_suffix(".json").read_bytes())
    with np.load(source, allow_pickle=False) as raw:
        images = {k: {"rgb": raw[k]} for k in ("head_camera", "left_camera", "right_camera")}
        obs = {"observation": images, "joint_action": {"vector": raw["state"]}}
    for camera, fields in images.items():
        assert sha(fields["rgb"].tobytes()) == record["obs"]["observation"][camera]["rgb"]["sha256"]
    return obs, record["instruction"], record["info"]


def cpu_policy(bench, text):
    """Full C scheduling with small untrained experts, CPU-only stand-ins for VAE and text."""
    benchmark, dim, _, _, expected = native_policy.SPECS[bench]
    torch.manual_seed(42)
    v, a = expert_configs(dim)
    for cfg in (v, a):
        cfg.update(hidden_dim=32, ffn_dim=48, num_heads=2, attn_head_dim=24, freq_dim=32)
    model = LoopedWAM(WanVideoDiT(**v), ActionDiT(**a), nn.Identity(), dim)
    model.encode_image = lambda image: torch.nn.functional.adaptive_avg_pool2d(
        image.float().mean(dim=1, keepdim=True), (4, 4)).unsqueeze(2).expand(-1, 16, -1, -1, -1).contiguous()
    p = native_policy.StaticPolicy.__new__(native_policy.StaticPolicy)
    p.bench, p.device, p.t5 = bench, torch.device("cpu"), "cpu-fixture"
    base = p.base = native_policy.Policy.__new__(native_policy.Policy)
    base.model = LoopedWAME(model).eval().requires_grad_(False)
    stats = A / "weights" / ("robotwin50" if bench == "twin" else "robocasa_gr1") / "LoopedWAM-E/dataset_stats.json"
    assert sha(stats.read_bytes()) == expected
    base.normalizer = load_normalizers(stats, MODES[benchmark])
    base.elastic, base.action_dim, base.action_loops, base.steps, base.seed = True, dim, 4, 2, 42
    base.text = PromptEncoder("", device="cpu")
    base.text.memo[DEFAULT_PROMPT.format(task=text)] = (torch.randn(128, 4096), torch.ones(128, dtype=torch.bool))
    return p


class NativeTest(unittest.TestCase):
    def test_fixed_cells(self):
        rng = random.getstate()
        for n in (0, 1, 24, 100, 1200, 10000):
            self.assertEqual([harness.shard(range(n), 8, i) for i in range(8)],
                             [list(range(i, n, 8)) for i in range(8)])
        for bench in ("gr1", "twin"):
            cells = worker.cells(bench)
            shards = [harness.shard(cells, 8, i) for i in range(8)]
            self.assertEqual(shards, [cells[i::8] for i in range(8)])
            self.assertEqual(len(set(x for row in shards for x in row)), len(cells))
        self.assertEqual(rng, random.getstate())
        for args in [(0, 0), (8, 8), (2, -1)]:
            with self.assertRaises(ValueError):
                harness.shard(range(2), *args)

    def test_public_predict_pair(self):
        obs, text = {"native": object()}, "  exact prompt\n"
        pair = (np.array([[0.0, -0.0]], dtype=">f8"), {"timing_ns": 1234, "opaque": object()})
        calls = []

        def predict(path, observation, phrase, *, timed):
            self.assertIs(observation, obs)
            self.assertIs(phrase, text)
            calls.append((path, timed))
            return pair

        host = harness.NativeB1(predict)
        with patch.object(socket, "socket", side_effect=AssertionError("no sockets")), \
                patch.object(host._server, "predict", wraps=host._server.predict) as entry:
            self.assertIs(host.predict("C", obs, text, timed=True), pair)
            self.assertIs(host("C", obs, text), pair)
            self.assertEqual(entry.call_count, 2)
            for call in entry.call_args_list:
                self.assertIs(call.args[0], obs)
                self.assertIsNone(call.args[1].request)
        self.assertEqual(calls, [("C", True), ("C", False)])
        self.assertFalse(host._server._dispatch_running)
        self.assertIsNone(host._server._send_stream)
        self.assertIsNone(host._server.chunk_size)
        self.assertFalse(host._server._chunk_buffers)

    def test_independent_sessions(self):
        active = 0
        seen = []

        def predict(path, obs, text, *, timed):
            nonlocal active
            if text == "break":
                raise ArithmeticError("propagate")
            self.assertEqual(active, 0)
            active += 1
            time.sleep(.001)
            seen.append((text, obs["step"]))
            active -= 1
            return (obs, {})

        host = harness.NativeB1(predict)
        sessions = [host.session(f"cell-{i}", 0) for i in range(4)]

        def dispatch(i):
            for step in range(4):
                self.assertEqual(sessions[i].step, step)
                sessions[i].predict("C", {"step": step}, str(i))
            return sessions[i].step

        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(dispatch, range(4))), [4] * 4)
        for i in range(4):
            self.assertEqual([s for key, s in seen if key == str(i)], list(range(4)))
        self.assertEqual(host.session("cell-0", 1).step, 0)
        with self.assertRaises(ArithmeticError):
            sessions[0]("C", {}, "break")
        self.assertEqual(sessions[0].step, 4)
        with self.assertRaises(ValueError):
            sessions[0]("C", {"video.ego_view": [0, 1]}, "bad")
        with self.assertRaises(ValueError):
            host._server.predict_batch([{}, {}], [s.context for s in sessions[:2]])
        self.assertEqual(len(seen), 16)

    def test_signature(self):
        payload = harness.provenance()
        result = subprocess.check_output([sys.executable, "-c",
            "import native_harness as h;print(h.provenance()['signature'])"], cwd=BASE)
        self.assertEqual(payload["signature"], result.decode().strip())
        payload["sources_sha256"].clear()
        self.assertEqual(len(harness.provenance()["sources_sha256"]), 9)

    def test_native_rollout(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        for bench, fixture in (("gr1", gr1_input), ("twin", twin_input)):
            with self.subTest(bench=bench):
                obs, text, scene = fixture()
                raw = worker.describe(bench, obs)
                policy = cpu_policy(bench, text)
                direct, expected = policy.predict("C", obs, text)
                host = harness.NativeB1(policy.predict)
                session = host.session(bench, 0)
                cmd, meta = session.predict("C", obs, text)
                timed, empty = session.predict("C", obs, text, timed=True)
                self.assertEqual(empty, {})
                self.assertEqual(meta, expected)
                self.assertEqual((meta["B"], meta["H"], meta["action_blocks"], meta["prefills"]), (1, 32, 60, 1))
                self.assertEqual(worker.describe(bench, obs), raw)
                reference = worker.native(bench, direct, scene)
                for got in (cmd, timed):
                    actual = worker.native(bench, got, scene)
                    self.assertEqual(actual.shape, (24, 14) if bench == "twin" else (12, 29))
                    self.assertEqual(reference.dtype, actual.dtype)
                    self.assertEqual(reference.tobytes(), actual.tobytes())
                self.assertEqual(session.step, 2)
                print(json.dumps(dict(bench=bench, dispatch="CPU reduced C", obs_sha256=raw,
                     text_sha256=sha(text.encode()), native_controls_sha256=sha(reference.tobytes()),
                     controls_shape=list(reference.shape), dtype=str(reference.dtype),
                     noise_sha256=expected["noise"]["sha256"], metadata_equal=True, timed_equal=True)))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main(verbosity=2)
