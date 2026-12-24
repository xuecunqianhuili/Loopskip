"""CPU verification of R08 archive contents, optimization trace, probes and event timings."""
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np

from common import (
    OUT, C, LOG, DATA, STATS, STEPS, SIZE, WARM, PER_EPOCH, OFFICIAL_MODEL,
    OFFICIAL_SHA, OFFICIAL_STATS_SHA, digest, read,
)
from records08 import B10, B8, N2, CASES, matches

PARTS = ("translation", "rotation", "gripper")
PROBE_EPOCHS = tuple(range(5, 31, 5))
TIMINGS = (B10, "B0_32_10_N2", "H8_best_N5", N2)


def verify_weights():
    manifest = read(OUT / "manifest.json")
    matches(manifest, source_sha256=OFFICIAL_SHA, stats_sha256=OFFICIAL_STATS_SHA, horizon=8)
    files = manifest["files"]
    entries = {}
    for line in (OUT / "weights.sha256").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        assert name not in entries
        entries[name] = sha
    assert set(entries) == set(files)
    required = {"checkpoints/latest.pt": STEPS}
    for ep in (15, 30):
        required[f"checkpoints/ckpt_ep{ep}.pt"] = ep * PER_EPOCH
    for ep in (10, 15, 20, 25, 30):
        for directory in ("weights", "checkpoints"):
            required[f"{directory}/H8_ep{ep}_ema.pt"] = ep * PER_EPOCH
    actual = {str(p.relative_to(OUT)) for d in ("weights", "checkpoints") for p in (OUT / d).glob("*.pt")}
    assert actual == required.keys() == files.keys()
    # Hash each inode once, also checking the size and digest of each link's target.
    seen = {}
    for name, step in sorted(required.items()):
        p = OUT / name
        stat = p.stat()
        assert p.resolve().is_relative_to(OUT)
        inode = (stat.st_dev, stat.st_ino)
        if inode not in seen:
            print(f"SHA256 {name} ({stat.st_size:,} bytes)", flush=True)
            seen[inode] = digest(p)
        assert entries[name] == seen[inode]
        matches(files[name], step=step, size_bytes=stat.st_size, sha256=seen[inode])
        assert Path(files[name]["path"]).resolve() == p.resolve()
        if name.startswith("checkpoints/H8"):
            assert entries[name] == entries["weights/" + p.name]
    updates = [json.loads(line) for line in (LOG / "saves.jsonl").read_text().splitlines()]
    rolling = {r["step"]: r for r in updates if Path(r["path"]).name == "latest.pt"}
    planned = set(range(1000, STEPS + 1, 1000)) | set(range(PER_EPOCH, STEPS + 1, PER_EPOCH))
    assert rolling.keys() == planned, sorted(planned - rolling.keys())
    for step, record in rolling.items():
        assert len(bytes.fromhex(record["sha256"])) == 32 and record["size_bytes"] > 0
    for ep in (15, 30):
        assert rolling[ep * PER_EPOCH]["sha256"] == files[f"checkpoints/ckpt_ep{ep}.pt"]["sha256"]
    assert entries["checkpoints/latest.pt"] == entries["checkpoints/ckpt_ep30.pt"]
    assert digest(OFFICIAL_MODEL) == OFFICIAL_SHA
    assert digest(STATS) == OFFICIAL_STATS_SHA
    return manifest


def probe_results(through=30):
    inp = read(C / "inputs.json")
    matches(inp, tasks=40, episodes=1712, size=SIZE)
    windows = read(C / "windows.json")
    matches(windows, status="PASS", tail_tests=[1712] * 8)
    obj = read(OUT / "probes_convergence.json")
    matches(obj, name="IN_DIST_PROBE", indices=windows["indices"])
    indices = np.asarray(obj["indices"])
    assert len(indices) == len(set(indices)) == 80
    assert indices.min() >= 0 and indices.max() < SIZE
    assert digest(DATA / "windows.npz") == inp["windows_sha256"]
    with np.load(DATA / "windows.npz") as arr:
        labels = arr["prompt_id"][indices]
        assert np.array_equal(np.bincount(labels), np.full(40, 2))
        ends = np.cumsum(arr["episode_lengths"])
        episodes = np.searchsorted(ends, indices, side="right")
        assert len(set(episodes)) == 80 and (indices + 8 <= ends[episodes]).all()
    if through < 30:
        obj["epochs"] = {k:v for k,v in obj["epochs"].items() if int(k) <= through}
    assert set(obj["epochs"]) == {str(e) for e in PROBE_EPOCHS if e <= through}
    for ep, row in obj["epochs"].items():
        for mode in ("N5", "N2"):
            sample = read(C / f"probe_ep{ep}_{mode}.json")
            assert sample["indices"] == obj["indices"]
            z = np.asarray(sample["physical_error"], dtype=np.float64)
            assert z.shape == (80, 8, 7) and np.isfinite(z).all()
            for part, x in zip(PARTS, np.split(z, (3, 6), axis=2), strict=True):
                l1, mse = (row[mode][part][m] for m in ("l1", "mse"))
                assert math.isclose(l1, np.abs(x).mean(), rel_tol=1e-10)
                assert math.isclose(mse, np.square(x).mean(), rel_tol=1e-10)
                assert math.isfinite(mse) and 0 <= l1 and l1 ** 2 <= mse + 1e-7
    return obj


def gates():
    gate = read(C / "checkpoint_gate.json")
    matches(gate, status="PASS", official_clean_start=True)
    cfg = read(C / "training_config.json")
    matches(cfg, source=OFFICIAL_SHA, stats_sha256=OFFICIAL_STATS_SHA, world=8, global_batch=128, horizon=8,
            execution=8, loops=4, epochs=30, per_epoch=PER_EPOCH, steps=STEPS, warmup=WARM, min_lr_factor=.01,
            peak=[1e-4, 2e-5], seed=42, betas=[.9, .95], eps=1e-8, decay=.01, clip=1., amp="bf16",
            weights="fp32", tf32=True, sdpa=True, fused=True, normalization="min/max")
    assert cfg["micro"] * cfg["accum"] == 16
    assert cfg["use_gradient_checkpointing"] and cfg["recompute"] and cfg["checkpoint_stride"] in (1,3)
    matches(cfg["loss"], fm=.5, local=1, end=.5, grip=.1, sc_fraction=.25, N=[8, 5, 4, 2])
    for row in (gate["gradients"], read(C / "train_gradient.json")):
        matches(row, use_gradient_checkpointing=True,
                visual_checkpoint_slots=list(range(cfg["checkpoint_stride"],31,cfg["checkpoint_stride"])),
                bf16=True, sdpa=True, tf32=True, adamw_fused=True, find_unused_parameters=False,
                gradient_as_bucket_view=True, no_sync_microbatches=cfg["accum"] - 1)
        assert all(math.isfinite(g) for g in row["norms"].values())
    for mode, start, end in (("dry", 0, 50), ("save", 0, 10), ("reload", 10, 15)):
        matches(gate[mode], config=cfg, started_step=start, step=end)
    dry = gate["dry"]
    assert set(r["rank"] for r in dry["ranks"]) == set(range(8))
    assert min(r["min_free_gib"] for r in dry["ranks"]) == dry["minimum_free_gib"] >= 4
    assert max(r["data_wait_fraction"] for r in dry["ranks"]) == dry["max_data_wait"] < .05
    assert max(r["peak_alloc_gib"] for r in dry["ranks"]) == dry["peak_alloc_gib"]
    assert max(r["sec_step"] for r in dry["ranks"]) == dry["sec_step"]
    curve = list(csv.DictReader(gate["dry_trajectory"]))
    assert [int(r["step"]) for r in curve] == list(range(1, 51))
    assert all(math.isfinite(float(v)) for r in curve for v in r.values())
    assert gate["save"]["pid"] != gate["reload"]["pid"]
    matches(gate["regression"], step=10, step_error=0, lr_error=0, ema_max_abs_error=0, stats_rejected=True,
            pid=gate["reload"]["pid"], saved_pid=gate["save"]["pid"], lr=gate["save"]["lr"])
    required = {"model_state_dict", "ema_state_dict", "optimizer_state_dict", "scheduler_state_dict", "step",
                "epoch", "rng_states", "config", "horizon", "stats_sha256"}
    assert required <= set(gate["regression"]["fields"])
    matches(gate["forward"], status="PASS", horizon=8, batch=4, stats_sha256=OFFICIAL_STATS_SHA)
    for mode in ("N5", "N2"):
        matches(gate["forward"]["observations"][mode], shape=[4, 8, 7], identical=[True] * 4)
    return gate


def training():
    gate0 = read(C / "gate0.json")
    matches(gate0, status="PASS", horizon=8, official=OFFICIAL_SHA, stats=OFFICIAL_STATS_SHA,
            virtual=[0, 1, 2] + list(range(3, 9)) * 4 + [9, 10, 11],
            report=digest(OUT / "audit_architecture.md"))
    assert gate0["params"] == gate0["trainable"]
    gate1 = gates()
    fields = "step epoch lr_action lr_video loss_total loss_fm loss_sc grad_norm step_sec".split()
    metrics = OUT / "train_metrics.csv"
    with metrics.open(newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == fields
        rows = []
        for step, row in enumerate(reader, 1):
            assert int(row["step"]) == step and int(row["epoch"]) == (step - 1) // PER_EPOCH + 1
            values = {k: float(row[k]) for k in fields[2:]}
            assert all(math.isfinite(v) and v >= 0 for v in values.values()) and values["step_sec"] > 0
            factor = step / WARM if step <= WARM else 0.01 + 0.495 * (1 + math.cos(math.pi * (step - WARM) / (STEPS - WARM)))
            assert math.isclose(values["lr_action"], 1e-4 * factor, rel_tol=1e-6), step
            assert math.isclose(values["lr_video"], 2e-5 * factor, rel_tol=1e-6), step
            valid = SIZE % 128 if step % PER_EPOCH == 0 else 128
            mb = gate1["dry"]["config"]["micro"]
            sc = (valid // mb) * (mb // 4) + min(valid % mb, mb // 4)
            expected = ((valid - sc) * 0.5 * values["loss_fm"] + sc * values["loss_sc"]) / valid
            assert math.isclose(expected, values["loss_total"], rel_tol=1e-5), (step, expected, values)
            rows.append(values)
    assert len(rows) == STEPS == 30 * PER_EPOCH
    means = []
    for i in range(30):
        group = rows[i * PER_EPOCH:(i + 1) * PER_EPOCH]
        means.append(dict(epoch=i + 1, **{k: statistics.fmean(row[k] for row in group) for k in fields[2:]}))
    done = read(C / "train_done.json")
    matches(done, step=STEPS, config=gate1["dry"]["config"])
    hours = done["elapsed"] / 3600
    assert hours > 0
    restart_path = LOG / "restarts.jsonl"
    restarts = [json.loads(line) for line in restart_path.read_text().splitlines()] if restart_path.exists() else []
    monitor_file = LOG / "health.jsonl"
    monitor = [json.loads(line) for line in monitor_file.read_text().splitlines()] if monitor_file.exists() else []
    watch = dict(samples=len(monitor), sha256_checked=sum(r["checkpoint"]["status"] == "SHA256_OK" for r in monitor),
                 memory_warnings=sum("warning_memory" in r for r in monitor),
                 stale_warnings=sum("warning" in r for r in monitor))
    old = C / "no_recompute/checkpoint_gate.json"
    ref = read(old)["dry"] if old.exists() else None
    if ref:
        assert ref["step"] == 50 and not ref["config"]["recompute"]
        assert ref["config"]["source"] == OFFICIAL_SHA
    return dict(no_recompute=ref,gate0=gate0, checkpoint_gate=gate1, done=done, restarts=restarts, steps=STEPS, watch=watch,
                hours=hours, gpu_hours=hours * 8, epoch_means=means, metrics_sha256=digest(metrics))


def profile(result, batch, case, data):
    a = np.asarray(data)
    assert a.shape == (100, 5) and (a > 0).all() and np.isfinite(a).all()
    assert result["peak_alloc_gib"] > 0 and result["wall_seconds"] > 0
    assert math.isclose(result["requests_per_s"], 100 * batch / result["wall_seconds"])
    assert result["N"] == int(case[-1])
    for metric, samples in zip(("vae", "prefill", "vis", "act", "total", "act_per_step"), [*a.T, a[:, 3] / result["N"]]):
        for key, value in zip(("mean", "p50", "p95", "max"),
                              (samples.mean(), np.median(samples), np.percentile(samples, 95), samples.max())):
            assert math.isclose(result[metric + "_ms"][key], value, abs_tol=1e-8), (case, batch, metric, key)


def timing(evidence):
    scores = evidence["scores"]
    timer = read(OUT / "latency_benchmark.json")
    matches(timer["protocol"], warmup=25, iterations=100, cuda_graph=False, weights="fp32",
            amp="bf16", uuid=read(C / "health_0.json")["visible"])
    assert timer["normalization"] == OFFICIAL_STATS_SHA
    assert timer["weight_sha256"] == {k: OFFICIAL_SHA if k.startswith("B0") else scores[N2]["sha256"] for k in TIMINGS}
    assert digest(C / "bench_images.pt") == timer["protocol"]["images"]["sha256"]
    for batch in (1, 4):
        summary = timer[f"batch{batch}"]
        assert set(summary) == set(TIMINGS)
        for case, row in summary.items():
            baseline = case.startswith("B0")
            matches(row, H=32 if baseline else 8, E=10 if baseline else 8, K=4)
            profile(row, batch, case, read(LOG / f"timing_{batch}_{case}.json"))
    assert set(timer["episode_estimates"]) == set(scores) == set(CASES)
    for case in CASES:
        row = timer["episode_estimates"][case]
        proxy = B10 if case in (B10, B8) else (N2 if case == N2 else "H8_best_N5")
        per_plan = timer["batch1"][proxy]["total_ms"]["mean"]
        matches(row, total_plans=scores[case]["plans"], timing_case=proxy, episodes=2000)
        assert math.isclose(row["mean_plans"], scores[case]["mean_plans"])
        assert math.isclose(row["mean_ms"], row["mean_plans"] * per_plan)
    return timer


def fingerprints():
    """Cover other CSV files and raw SQLite bytes as well as independently regenerated reports."""
    paths = [OUT / f for f in ("env.sh", "reproduce_commands.sh", "audit_architecture.md", "code_diff.patch",
                                "weights.sha256", "manifest.json", "probes_convergence.json", "latency_benchmark.json")]
    paths.extend((OUT / "src").rglob("*.py"))
    paths.extend(p for p in C.rglob("*.json") if p.name != "devices.json")
    paths.append(LOG / "saves.jsonl")
    paths.extend(p for p in (LOG / "health.jsonl", LOG / "restarts.jsonl", LOG / "monitor_exceptions.jsonl") if p.is_file())
    paths.extend((OUT / "plans").glob("*.json"))
    paths.extend((OUT / "recordings").rglob("*.sqlite"))
    paths.extend(p for p in (OUT / "review/eval_interruptions").rglob("*") if p.is_file())
    paths.extend(OUT.rglob("*.csv"))
    paths.extend(p for p in (OUT/"review/ruler_v1").rglob("*") if p.is_file())
    return {str(p.relative_to(OUT)): digest(p) for p in sorted(paths)}
