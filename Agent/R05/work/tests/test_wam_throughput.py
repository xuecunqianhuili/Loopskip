"""CPU parity checks for the rollout scheduler, dispatch and prefetching."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from loopskip.wam.batched import predict_many
from loopskip.wam.model import LoopedWAMSkip
from loopskip.wam.policy import WAMSkipPolicy
from loopskip.wam.rendering import BoundaryCameras
from loopskip.wam.throughput import prefetch_one
from test_wam_and_core import _make_tiny_loopedwam


def test_prefetch_order_and_errors():
    assert list(prefetch_one([], int)) == []
    assert list(prefetch_one(iter(range(5)), lambda x: 2 * x)) == list(range(0, 10, 2))
    with pytest.raises(ValueError):
        list(prefetch_one(["1", "invalid"], int))


def test_boundary_render_restores_sensors():
    def camera(cache):
        return "new"

    camera.__modality__ = "image"
    names = ["agentview_image", "robot0_eye_in_hand_image"]
    sensors = {k: SimpleNamespace(_sensor=camera) for k in names}
    env = SimpleNamespace(env=SimpleNamespace(_observables=sensors))
    cams = BoundaryCameras(env, dict(zip(names, (5, 7))))
    cams.enable(False)
    assert [s._sensor({}) for s in sensors.values()] == [5, 7]
    assert all(s._sensor.__modality__ == "image" for s in sensors.values())
    cams.enable(True)
    assert all(s._sensor is camera for s in sensors.values())


class StateRouter:
    family = "state"

    def select_gear(self, features, tau, **kwargs):
        # Use the actual contact feature to dispatch to different action tails.
        return (features[:, -1] > 0).long() * (3 if kwargs["restrict_fast_video"] else 6)


class Gate:
    def should_use_fast12(self, features, threshold):
        return features[:, -2] > 0


@pytest.mark.parametrize("mode", ["1", "6", "router", "oracle"])
def test_batched_policy_and_gear_order(mode):
    torch.manual_seed(34)
    parent = _make_tiny_loopedwam()
    parent.encode_image = lambda images: images[:, :, None]
    p = WAMSkipPolicy.__new__(WAMSkipPolicy)
    p.model = LoopedWAMSkip(parent, action_horizon=8, end_prefix=8).eval()
    p.mode, p.video_mode = mode, "auto"
    p.action_horizon, p.exec_prefix, p.action_dim, p.steps = 8, 8, 7, 2
    p.device, p.seed, p.fixed_noise = torch.device("cpu"), 42, True
    p._compiled_slot0, p._compiled_tails = None, {}
    ident = SimpleNamespace(forward=lambda x: x, backward=lambda x: x)
    p.normalizer = {"action": ident, "state": ident}
    p.text = lambda text: (torch.full((4, 24), len(text) / 100.), torch.tensor([1, 1, 1, 0]).bool())
    p.router, p.video_gate, p.video_threshold = StateRouter(), Gate(), .12
    p.oracle_family, p.decision_mode, p.cost_lambda = "joint", "classify", .0
    p.gripper_weight, p.contact_weight, p.epsilon = 5., 25., (.08, .16)
    inputs = [(torch.randn(4, 4, 4), np.full(8, s, np.float32), "task" + "x" * i, delta)
              for i, (s, delta) in enumerate([(1., 0.), (-1., .01), (-1., 0.), (1., .01)])]
    ref = [p.infer_with_telemetry(*query) for query in inputs]
    out = predict_many(p, inputs)
    for (a, orig), (b, batch) in zip(ref, out):
        np.testing.assert_allclose(a, b, atol=3e-5, rtol=1e-4)
        for name in ("action_gears", "action_depths", "video_mode", "video_gate_used"):
            assert orig[name] == batch[name]
    if mode == "router":
        assert len({r["video_mode"] for _, r in out}) == 2
        assert len({r["action_gears"][0] for _, r in out}) >= 2
    p.fixed_noise = False
    with pytest.raises(ValueError, match="Rolling"):
        predict_many(p, inputs)
