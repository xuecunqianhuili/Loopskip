import copy
from io import BytesIO
from common import OUT, STATS, bind, read, save, validate, digest, SIZE
import numpy as np
import torch
from data30 import Frames, Norm, EPS, describe
from model30 import FM, masked_action_loss


def run():
    from adapter.eval_libero import to_libero_actions

    stats = read(STATS)
    dataset = Frames()
    report = dict(device="CPU", dtype="float32", stats_sha256=stats["sha256"], file_sha256=digest(STATS))
    for kind, x, normalizer in (("action", dataset.actions, dataset.a), ("state", dataset.states, dataset.s)):
        z = normalizer.encode(x)
        err = (x - normalizer.decode(z)).abs().max().item()
        assert torch.isfinite(z).all() and err < 1e-5 and z.abs().max() > 1
        z_cont = z[:, :6] if kind == "action" else z
        assert z_cont.mean(0).abs().max() < 1e-5 and (z_cont.std(0, unbiased=False) - 1).abs().max() < 1e-5
        report[kind] = dict(
            max_abs_error=err,
            max_abs_z=z.abs().max().item(),
            abs_gt_1=int((z_cont.abs() > 1).sum()),
            abs_gt_5=int((z_cont.abs() > 5).sum()),
            near_zero=stats[kind]["floored_indices"],
        )
    x = dataset.actions
    assert x[:, :6].abs().max() <= 1 and set(x[:, 6].unique().tolist()) == {0.0, 1.0}
    assert torch.equal(dataset.a.encode(x)[:, 6], 2 * x[:, 6] - 1)
    assert np.array_equal(to_libero_actions(x.numpy())[:, 6], 1 - 2 * x[:, 6].numpy())
    pred = torch.zeros(3, 7)
    pred[:, 6] = torch.tensor([-1.0, 0.0, 1.0])
    assert list(to_libero_actions(dataset.a.decode(pred).numpy())[:, 6]) == [1.0, 0.0, -1.0]
    report.update(max_physical_abs=x[:, :6].abs().max().item(), gripper="0/0.5/1 -> +1/0/-1")
    test = np.array([[1.0, 0.0], [1.0, 1.0e-10], [9.0e9, 8.0e9]])
    spec = describe(test, ["a", "b"], np.array([True, True, False]))
    assert spec["count"] == 2 and spec["floored_indices"] == [0, 1] and spec["scale"] == [EPS, EPS]
    assert spec["mean"] == [1.0, 5.0e-11] and torch.isfinite(Norm(spec).encode(torch.tensor(test[:2]))).all()
    report["synthetic_near_zero_and_mask"] = spec
    b = dataset[0, [SIZE - 1, SIZE - 3, -1, 0]]
    assert b["valid"].tolist() == [True, True, False, True]
    assert (~b["pad"]).sum(1).tolist() == [1, 3, 32, 32]
    val = dataset.a.decode(b["action"])
    assert val[0, 1:, :6].abs().max() < 1e-6 and val[0, :, 6].eq(x[-1, 6]).all()
    a = b["action"]
    bad = b["pad"] | ~b["valid"][:, None]
    altered = a.masked_fill(bad[..., None], 1000.0)
    err = masked_action_loss(altered, a, b["pad"]) * b["valid"]
    assert err.sum() == 0
    report["loss_from_injected_padding"] = float(err.sum())
    noise = b["noise"]
    xt = FM.add_noise(a, noise, b["t"])
    target = FM.training_target(a, noise, b["t"])
    assert torch.equal(target, noise - a)
    err = (xt - b["t"][:, None, None] / 1000.0 * target - a).abs().max().item()
    assert err < 1e-5
    for n in (4, 5, 6, 7):
        times, deltas = FM.build_inference_schedule(n, "cpu", torch.float32)
        q = noise
        for d in deltas:
            q = FM.step(target, d, q)
        assert torch.allclose(q, a, rtol=0, atol=1e-5)
    report["fm_inversion_error"] = err
    stats_payload = bind(stats)
    blocked = []
    for k in ("baseline", "stats_sha256", "stats_file_sha256", "stats", "missing"):
        item = copy.deepcopy(stats_payload)
        if k == "missing":
            del item["stats"]
        elif k == "stats":
            item[k]["action"]["mean"][0] += 1
        elif k != "baseline":
            item[k] = "0" * 64
        f = BytesIO()
        torch.save(item, f)
        f.seek(0)
        try:
            validate(torch.load(f, weights_only=True, map_location="cpu"))
        except ValueError:
            blocked.append(k)
    assert blocked == ["stats_sha256", "stats_file_sha256", "stats", "missing"]
    report.update(checkpoint_rejected=blocked, valid_rows=SIZE, status="PASS")
    save(OUT / "checks/data_tests.json", report)
    print(report)


if __name__ == "__main__":
    run()
