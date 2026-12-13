import pytest
import torch
from loopskip.models import GEAR_DEPTHS
from loopskip.models.depth_router import router_features
from loopskip.models.xsa_dit_block import exclusive_self_attention
from loopskip.flow.losses import elastic_loss, masked_mse
from loopskip.flow.rectified_flow import flow_pair, sample
from loopskip.eval.oracle_labeller import choose_gears


@pytest.mark.parametrize("gear,depth", list(enumerate(GEAR_DEPTHS)))
def test_actual_executed_blocks(model, inputs, gear, depth):
    visits = []
    hooks = [block.register_forward_hook(lambda *args: visits.append(1)) for block in [*model.prelude, *model.core, *model.coda]]
    result = model(*inputs, gear=gear)
    assert result.shape == inputs[0].shape
    assert len(visits) == depth
    for hook in hooks:
        hook.remove()


def test_shared_exits_equal_independent_paths(model, inputs):
    model.eval()
    exits = model(*inputs, deep_supervision=True, skip_gear=1)
    for gear in (1, 3, 4, 5, 6):
        torch.testing.assert_close(exits[gear], model(*inputs, gear=gear))


def test_xsa_orthogonality():
    v, a = torch.randn(2, 2, 3, 8), torch.randn(2, 2, 3, 8)
    assert (exclusive_self_attention(a, v) * v).sum(-1).abs().max() < 2e-6


def test_distillation_detaches_teacher():
    exits = {g: torch.randn(2, 3, 2, requires_grad=True) for g in (0, 3, 4, 5, 6)}
    target = torch.randn(2, 3, 2)
    loss, _ = elastic_loss(exits, target, None, 0, skip_weight=1.)
    grad = torch.autograd.grad(loss, exits[6], retain_graph=True)[0]
    expected = torch.autograd.grad(masked_mse(exits[6], target), exits[6])[0]
    torch.testing.assert_close(grad, expected)


def test_flow_direction_and_masks():
    target, noise = torch.ones(2, 3, 2), torch.zeros(2, 3, 2)
    x, v, t = flow_pair(target, torch.tensor([0., 1.]), noise)
    torch.testing.assert_close(x[0], noise[0])
    torch.testing.assert_close(x[1], target[1])
    torch.testing.assert_close(v, target - noise)
    mask = torch.ones_like(target)
    mask[:, -1] = 0
    pred = target.clone()
    pred[:, -1] = 10000
    assert masked_mse(pred, target, mask) == 0


def test_oracle_nonmonotonic_and_restricted():
    errors = torch.tensor([[.3, .01, .4, .2, .1, .02, 0], [.9, .8, .7, .6, .5, .4, 0.]])
    labels, matched = choose_gears(errors, torch.zeros(2), .05, .05)
    assert labels.tolist() == [1, 6]
    labels, matched = choose_gears(errors, torch.zeros(2), .05, .05, allowed=(0, 1, 2, 3))
    assert labels.tolist() == [1, 3]
    assert matched.tolist() == [True, False]


def test_state_only_features_do_not_leak_flow_time(model, inputs):
    x, t, obs = inputs
    model.eval()
    a = router_features(model, obs, x, t, "1d")
    b = router_features(model, obs, x * 10, 1 - t, "1d")
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_fullgraph_dispatch_equal_eager(model, inputs):
    model.eval()
    h, c = model.prepare(*inputs)
    # Dynamo fullgraph validation without heavyweight Inductor compilation.
    compiled = model.compile_gears(backend="eager")
    for g in range(7):
        torch.testing.assert_close(compiled[g](h, c), model.forward_core_and_coda(h, c, g))


def test_sampler_k_and_trace(model, inputs):
    _, _, obs = inputs
    model.eval()
    for k in (1, 2, 4):
        output, trace = sample(model, obs, k, gear=2)
        assert output.shape == (2, 3, 2)
        assert len(trace) == k
        assert all(row["depth"] == 7 for row in trace)

