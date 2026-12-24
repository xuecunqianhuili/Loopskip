"""Read-only inspection of an atomically committed M1 snapshot and the first half-hour."""

import csv, math, sys, time
import torch
from common import OUT, STATS, SHA, STEPS, read, save, validate, digest
from devices import now
from watch import held

T = OUT / "training/M1"
C = OUT / "checks"


@torch.no_grad()
def snapshot_check():
    path = T / "latest.pt"
    info = path.stat()
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    validate(ckpt)
    assert ckpt["kind"] == "raw+optimizer+ema" and ckpt["name"] == "M1"
    assert ckpt["native_sha256"] == SHA and ckpt["config"] == read(C / "dry_pass.json")["config"]
    step = ckpt["step"]
    shapes = read(C / "M1_parameters.json")
    norm = {}
    frozen = 0
    for group in ("params", "ema"):
        assert set(ckpt[group]) == set(shapes)
        for name, v in ckpt[group].items():
            assert (
                list(v.shape) == shapes[name]["shape"]
                and v.dtype == torch.float32
                and torch.isfinite(v).all()
            ), name
            if group == "ema" and not shapes[name]["trainable"]:
                assert torch.equal(ckpt["params"][name], v)
                frozen += v.numel()
        norm[group] = {k: float(v.norm()) for k, v in ckpt[group].items() if k.startswith("loop.")}
        assert norm[group]["loop.B_re.weight"] > 0 and norm[group]["loop.e2"] > 0
    opt = ckpt["optimizer"]
    assert int(opt["step"]) == step and opt["world_size"] == 8
    cursor = 0
    for name, (a, b, shape) in opt["layout"].items():
        assert (
            a == cursor
            and list(shape) == shapes[name]["shape"]
            and b - a == shapes[name]["n"]
            and shapes[name]["trainable"]
        )
        cursor = b
    expected = read(C / "initialization.json")["M1"]
    assert cursor == expected["trainable"] and cursor + frozen == expected["total"]
    for k in ("exp_avg", "exp_avg_sq"):
        state = opt[k]
        assert state.dtype == torch.float32 and 0 <= state.numel() - cursor < 8
        assert all(torch.isfinite(chunk).all() for chunk in state.split(4 * 1024**2))
        if k == "exp_avg_sq":
            assert state.min().item() >= 0.0
    assert info.st_ino == path.stat().st_ino
    summary = dict(
        utc=now(),
        path=str(path),
        atomic_snapshot=True,
        will_be_replaced=True,
        step=step,
        kind=ckpt["kind"],
        sha_stats_file=digest(STATS),
        optimizer_step=int(opt["step"]),
        elements=cursor,
        raw_and_ema_tensors=len(shapes),
        frozen=frozen,
        loop_norms=norm,
        bytes=info.st_size,
        status="PASS",
    )
    save(C / f"snapshot_{step}.json", summary)
    print(summary, flush=True)


def halfhour():
    assert held() and not (OUT / "training/M0").exists()
    s = read(C / "stage.json")
    assert s["label"] == "train_M1"
    p = read(T / "progress.json")
    start = p["unix"] - p["wall_s"]
    assert time.time() - start >= 1800 and time.time() - p["unix"] < 180
    with (OUT / "train_metrics.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) <= p["step"]]
    assert [int(x["step"]) for x in rows] == [1] + list(range(10, p["step"] + 1, 10))
    assert all(
        x["model"] == "M1" and all(math.isfinite(float(v)) for k, v in x.items() if k != "model")
        for x in rows
    )
    assert all(
        abs(float(x["loss_total"]) - 0.4 * float(x["loss_k1"]) - 0.6 * float(x["loss_k2"])) < 1e-6
        for x in rows
    )
    assert read(T / "sdpa.json")["dtype"] == "torch.bfloat16"
    tr = read(T / "forward_check.json")
    assert tr["require_backward_grad_sync"] == [False, True] and tr["packed"] and tr["status"] == "PASS"
    assert not tr["find_unused_parameters"] and tr["gradient_as_bucket_view"]
    assert p["step"] < STEPS
    active = read(C / "watch_last.json")
    assert active["controller_running"] and active["stage"]["label"] == "train_M1"
    assert active["reason"] == "1800 seconds"
    comm = dict(
        utc=now(),
        monitor_duration_s=time.time() - start,
        step=p["step"],
        recorded_rows=len(rows),
        progress=p,
        controller_alive=True,
        summary="M1 only",
        model_updates=STEPS,
        check_interval_s=1800,
        watch_last=active["utc"],
        no_nonfinite_values=True,
        stored_checkpoint_check=sorted(v.name for v in C.glob("snapshot_*.json")),
        status="PASS",
    )
    save(C / "first_30min.json", comm)
    print({k: v for k, v in comm.items() if k != "progress"}, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["snapshot"]:
        snapshot_check()
    elif sys.argv[1:] == ["30min"]:
        halfhour()
    else:
        raise SystemExit("select snapshot or 30min")
