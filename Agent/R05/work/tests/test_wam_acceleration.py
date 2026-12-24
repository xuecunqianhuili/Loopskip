"""Training parity and allocation checks with no physical devices required."""
import torch
import pytest

from test_wam_and_core import _make_tiny_loopedwam
from loopskip.wam.train import LoopedWAMSkip, activation_budget
from scripts.wam_libero.training_gpus import choose
from scripts.wam_libero.inspect_training import timing_rows


def test_timing_only_counts_complete_cycles_in_current_mode():
    old = [{} for _ in range(22)]
    fast = [dict(compile_teacher=True) for _ in range(41)]
    precise = [dict(compile_teacher=True, emulate_precision_casts=True) for _ in range(42)]
    assert timing_rows(old + fast) == fast[-21:]
    assert timing_rows(old + fast + precise[:4]) == []
    assert timing_rows(old + fast + precise) == precise[-21:]


def test_resource_policy():
    info = {str(i): (str(i), 45000) for i in range(5)}
    assert choose(list(info), 4, info, {"1"}, True) == ["0", "2", "3", "4"]
    assert not choose(list(info)[:4], 4, info, {"1"}, True)
    assert choose(list(info)[:4], 4, info, {"1"}, False) == list(info)[:4]
    for h in (8, 32):
        assert activation_budget(45, h, 32) < activation_budget(78, h, 32) <= 300
        assert activation_budget(18, h, 32) == 0


@pytest.mark.parametrize("h,gear,fast", [(8, 6, False), (32, 1, True)])
def test_dense_and_partial_gradients(h, gear, fast):
    torch.manual_seed(91)
    m = LoopedWAMSkip(_make_tiny_loopedwam(), action_horizon=h, end_prefix=min(h, 10))
    s = dict(first_frame_latents=torch.randn(2, 4, 1, 4, 4), proprio=torch.randn(2, 1, 8),
             context=torch.randn(2, 5, 24), context_mask=torch.tensor([[True, True, False, False, False]] * 2),
             action=torch.randn(2, 32, 7), action_is_pad=torch.zeros(2, 32, dtype=torch.bool),
             action_scale=torch.ones(7), action_offset=torch.zeros(7), sample_valid=torch.ones(2, dtype=torch.bool))
    noise = (torch.randn(2, 32, 7), torch.randn(2, 32, 7), torch.rand(2))
    def run():
        m.zero_grad(set_to_none=True)
        loss, logs = m(s, gear, 2, *noise, video_mode="fast12" if fast else "full30")
        loss.backward()
        return logs, {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    base = run()
    m.dense_first_frame = True
    m.activation_budget = 6
    torch.testing.assert_close(run(), base, rtol=2e-4, atol=1e-5)
