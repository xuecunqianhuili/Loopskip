"""Full-width CPU FP32 gate. Never saves test updates to training or inference weights."""

import gc
import time
import torch
from common import OUT, WARM, read, save, digest
from model30 import FM, INIT, load_model, masked_action_loss
from data30 import Frames, transfer


def test():
    assert not torch.cuda.is_initialized()
    assert read(OUT / "checks/initialization.json")["init_sha256"] == digest(INIT)
    torch.manual_seed(42)
    ds = Frames()
    batch = transfer(ds[0, [147239]], ds.context("cpu"), "cpu")
    z = FM.add_noise(batch["action"], batch["noise"], batch["t"])
    t = batch["t"]
    started = time.monotonic()
    dense = load_model("M0").eval()
    net = load_model("M1").eval()
    assert all(torch.equal(net.get_parameter(k), v) for k, v in dense.named_parameters())
    loop = net.loop
    assert loop.B_re.weight.count_nonzero() == loop.e2.count_nonzero() == loop.b2.count_nonzero() == 0
    assert loop.b2.sigmoid().eq(0.5).all() and loop.norm.weight.eq(1).all()
    assert 0.019 < loop.A_re.weight.std() < 0.021
    metrics = dict(
        device="cpu",
        dtype="FP32",
        window=147239,
        time_1000=t.tolist(),
        shared_parameters_identical=True,
        beta2_initial=0.5,
        A_std=float(loop.A_re.weight.detach().std()),
    )
    with torch.no_grad():
        ref = dense.velocity(z, t, dense.prefill(batch), 1)
        del dense
        print("Dense", ref.abs().max().item(), flush=True)
        base = net.velocity(z, t, net.prefill(batch), 1)
        net.trace = dict(video=[], action=[])
        counts = [0 for _ in range(30)]

        def count(i):
            def hook(*args):
                counts[i] += 1

            return hook

        hooks = [b.self_attn.k.register_forward_hook(count(i)) for i, b in enumerate(net.video.blocks)]
        cond = net.prefill(batch)
        version = [v._version for pair in cond[0] for v in pair]
        out = net.velocity(z, t, cond, 2)
        assert version == [v._version for pair in cond[0] for v in pair]
        for h in hooks:
            h.remove()
        trace = net.trace
        net.trace = None
        assert counts == [1] * 30
        assert [v[0] for v in trace["video"]] == list(range(30))
        layers = [item[0] for item in trace["action"]]
        assert layers == [*range(20), *range(10, 30)]
        assert all((i, k, v) == trace["video"][i] for i, _, k, v, *_ in trace["action"])
        assert len({item[4:6] for item in trace["action"]}) == 1
        assert len({item[6] for item in trace["action"] if item[1] == 1}) == 1
        assert len({item[6] for item in trace["action"]}) == 2
        metrics.update(
            k1_max_abs=float((base - ref).abs().max()),
            k2_max_abs=float((out - ref).abs().max()),
            observed_action_1based=[i + 1 for i in layers],
            visual_key_projections=counts,
            same_cache_and_rope_and_time=True,
            cache_versions_unchanged=True,
            tail_uses_original_time=True,
        )
        assert max(metrics["k1_max_abs"], metrics["k2_max_abs"]) < 1e-5, metrics
        net.pack = True
        v1, v2, delta = net.velocity(z, t, cond, "both")
        metrics.update(
            packed_max_abs=max(float((v1 - base).abs().max()), float((v2 - out).abs().max())),
            step0_delta2=float(delta[0]),
        )
        assert delta.eq(0).all()
        del cond
        print("Step zero", metrics, flush=True)
    gc.collect()
    net.pack = metrics["packed_max_abs"] < 1e-5
    net.train()
    # Check that each supervised tail independently reaches the visual branch.
    cond = net.prefill(batch)
    v1, v2, _ = net.velocity(z, t, cond, "both")
    target = batch["noise"] - batch["action"]
    terms = [(masked_action_loss(v, target, batch["pad"]) * FM.training_weight(t)).sum() for v in (v1, v2)]
    branch = []
    for term in terms:
        norms = [g.norm().item() for g in torch.autograd.grad(term, cond[0][14], retain_graph=True)]
        assert all(0 < x < float("inf") for x in norms)
        branch.append(norms)
    metrics["visual_k_v_grad_norm_layer_15_by_branch"] = branch
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=3e-5 / WARM, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8, foreach=False
    )
    for step in (1, 2):
        opt.zero_grad(set_to_none=True)
        loss = 0.4 * terms[0] + 0.6 * terms[1] if step == 1 else net(batch)[0]
        loss.backward()
        unused = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, unused
        grads = {k: p.grad.norm().item() for k, p in loop.named_parameters()}
        grads.update(
            visual_layer_1_k=net.video.blocks[0].self_attn.k.weight.grad.norm().item(),
            visual_layer_30_v=net.video.blocks[29].self_attn.v.weight.grad.norm().item(),
        )
        assert grads["B_re.weight"] > 0 and grads["e2"] > 0 and (step == 1 or grads["b2"] > 0)
        assert grads["visual_layer_1_k"] > 0 and grads["visual_layer_30_v"] > 0
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        metrics[f"backward_{step}"] = dict(
            loss=loss.item(), grads=grads, grad_norm=norm.item(), unused=unused
        )
        print("backward", step, metrics[f"backward_{step}"], flush=True)
        if step == 1:
            opt.step()
            del terms, cond, v1, v2
    assert not torch.cuda.is_initialized()
    metrics.update(
        status="PASS",
        duration_s=time.monotonic() - started,
        packed_eligible=net.pack,
        optimizer_step_discarded=True,
    )
    save(OUT / "checks/model_tests.json", metrics)


if __name__ == "__main__":
    test()
