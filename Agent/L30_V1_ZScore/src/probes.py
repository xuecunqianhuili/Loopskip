"""Read-only comparisons on fixed in-distribution slices. No simulated success signal is used."""

from collections import defaultdict
from common import OUT, STATS, read, save
from data30 import Frames, transfer, Norm
from model30 import FM, load_model, masked_action_loss
from inference import weight_path, initial_noise
from devices import require
import os
import torch
import numpy as np


def relative(after, before):
    return (after - before).float().flatten(1).norm(dim=-1) / (before.float().flatten(1).norm(dim=-1) + 1e-8)


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    assert np.isfinite(a).all()
    return dict(mean=float(a.mean()), p50=float(np.median(a)), p90=float(np.quantile(a, 0.9)))


def errors(pred, gt, pad):
    for name, sl in (("translation", slice(0, 3)), ("rotation", slice(3, 6)), ("gripper", slice(6, 7))):
        diff = (pred - gt)[:, :, sl]
        idx = (~pad).float()
        for typ, err in (("l1", diff.abs()), ("mse", diff.square())):
            yield f"{name}_{typ}", (err.mean(-1) * idx).sum(1) / idx.sum(1).clamp_min(1)


def fixed_ids(ds):
    candidates = torch.nonzero(ds.ends - torch.arange(len(ds)) >= 32).flatten()
    # Two fixed, unpadded observation anchors per prompt. All stay in the training set.
    indices = []
    for j in range(40):
        possible = candidates[ds.labels[candidates] == j]
        indices.extend(int(possible[(len(possible) * p) // 3]) for p in (1, 2))
    assert len(set(indices)) == 80
    return indices


@torch.inference_mode()
def probe():
    require(int(os.environ["L30_GPU"]))
    model = load_model("M1", "cuda", weight_path("M1")).eval().requires_grad_(False)
    frames = Frames()
    text = frames.context("cuda")
    norm = Norm(read(STATS)["action"], "cuda")
    ids = fixed_ids(frames)
    model.pack = False  # Compare the exact single-branch inference kernels.
    beta = model.loop.b2.sigmoid().cpu().numpy()
    params = dict(
        beta2=dict(
            mean=float(beta.mean()),
            std=float(beta.std()),
            min=float(beta.min()),
            max=float(beta.max()),
            quantiles={str(p): float(np.quantile(beta, p)) for p in (0.05, 0.25, 0.5, 0.75, 0.95)},
        ),
        A_re=float(model.loop.A_re.weight.norm()),
        B_re=float(model.loop.B_re.weight.norm()),
        e2=float(model.loop.e2.norm()),
    )
    records = defaultdict(lambda: defaultdict(list))

    def log(group, k, data):
        records[group][k].append(data.detach().float())

    times, deltas = FM.build_inference_schedule(5, "cuda", torch.float32)
    for start in range(0, len(ids), 4):
        b = transfer(frames[0, ids[start : start + 4]], text, "cuda")
        real = norm.decode(b["action"])
        initial = initial_noise(len(real), "cuda")
        x1 = x2 = initial
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cond = model.prefill(b)
            for i, (t, dt) in enumerate(zip(times, deltas), 1):
                ts = t.expand(len(real))
                # Same input for both velocity heads on the K=2 ODE trajectory.
                a, b2, d = model.velocity(x2, ts, cond, "both")
                log(f"t{i}", "delta2", d)
                log(f"t{i}", "velocity_correction", relative(b2, a))
                x1 = FM.step(model.velocity(x1, ts, cond, 1), dt, x1)
                x2 = FM.step(b2, dt, x2)
                # Direct FM paths have known velocity targets at every noise level.
                xt = FM.add_noise(b["action"], initial, ts)
                target = initial - b["action"]
                v1 = model.velocity(xt, ts, cond, 1)
                v2 = model.velocity(xt, ts, cond, 2)

                def loss(v):
                    return masked_action_loss(v, target, b["pad"])

                for k, v in (("K1", v1), ("K2", v2)):
                    l = loss(v)
                    log(f"t{i}", k + "_fm", l)
                    log(f"t{i}", k + "_fm_weighted", l * FM.training_weight(ts))
                    x0 = norm.decode(xt - (t / 1000.0) * v)
                    for key, val in errors(x0, real, b["pad"]):
                        log(f"t{i}", k + "_" + key, val)
                for block in range(10, 20):
                    dropped = model.velocity(xt, ts, cond, 2, drop=block)
                    speed = relative(dropped, v2)
                    cost = loss(dropped) - loss(v2)
                    for key, val in (("relative_velocity_l2", speed), ("fm_increase", cost)):
                        log(f"skip_{block + 1}", key, val)
                        log(f"skip_{block + 1}_t{i}", key, val)
            for k, x in (("K1", x1), ("K2", x2)):
                for key, val in errors(norm.decode(x), real, b["pad"]):
                    log("ode_final", k + "_" + key, val)
    result = {
        g: {k: stats(torch.cat(v).cpu().numpy()) for k, v in entries.items()}
        for g, entries in records.items()
    }
    ranked = sorted(range(11, 21), key=lambda j: result[f"skip_{j}"]["fm_increase"]["mean"], reverse=True)
    save(
        OUT / "probes_loop_diagnostics.json",
        dict(
            split="IN_DIST_PROBE",
            indices=ids,
            seed=42,
            label="训练分布内固定切片，无独立验证集，不代表泛化性能",
            times=times.tolist(),
            parameters=params,
            protocol="delta and velocity correction on K2 ODE. FM and skip sensitivity on shared straight paths. Physical x0 by x_t-sigma*v, final ODE evaluated separately. Gripper before environment binarization.",
            rank_by_mean_fm_increase=ranked,
            metrics=result,
            ema_sha256=read(OUT / "training/M1/done.json")["ema_sha256"],
        ),
    )


if __name__ == "__main__":
    probe()
