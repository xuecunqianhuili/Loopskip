"""Additional Gate 1 speed checks. All probes start from native initialization and discard their updates."""

import json
import statistics
from common import OUT, read, save, STEPS, digest
from devices import now
from train30 import shards

C = OUT / "checks"
NAMES = ("M0", "M1")


def validate(info, cfg, expected):
    assert info["config"] == cfg and info["step"] == expected and info["finite"] and not info["unused"]
    assert len(info["device_metrics"]) == 8 and info["steady_steps_s"] > 0
    return info


def summary(d):
    return dict(
        step_s=1 / d["steady_steps_s"],
        eta_h=d["eta_full_seconds"] / 3600,
        max_alloc_gib=max(g["peak_alloc_gib"] for g in d["device_metrics"]),
        max_reserved_gib=d["peak_reserved_gib"],
        min_free_gib=d["min_free_gib"],
        max_wait=d["max_data_wait"],
    )


def details(attempt, name):
    folder = OUT / "dry" / attempt / name
    d = {}
    for key in ("forward_check", "sdpa"):
        file = folder / f"{key}.json"
        if file.exists():
            value = read(file)
            if key == "forward_check":
                value.pop("all_shapes")
            if key == "sdpa" and attempt == "a1" and name == "M1" and value["dtype"] == "torch.float16":
                value["outside_autocast_default"] = value.pop("dtype")
                value["note"] = (
                    "Initial probe queried the dtype outside the autocast context. See later runtime trace for actual BF16 projections."
                )
            d[key] = value
    f = folder / "phase_ms.jsonl"
    if f.exists():
        data = [json.loads(s)["ms"] for s in f.read_text().splitlines()]
        d["cuda_event_mean_ms"] = {key: statistics.fmean(r[key] for r in data) for key in data[0]}
    return d


def check_options(base, models, run_ddp, stage, attempts):
    source = {m: validate(models[m], base, 100) for m in NAMES}
    source_sec = sum(1 / d["steady_steps_s"] for d in source.values())
    baseline = dict(
        config=base,
        results={m: summary(d) for m, d in source.items()},
        details={m: details(base["attempt"], m) for m in NAMES},
    )
    trials = []

    def trial(label, cap, recompute, bucket=None, full=False):
        cfg = dict(base, attempt=label, micro_cap=cap, recompute=recompute, shards=shards(8, cap))
        if bucket:
            cfg["bucket_mb"] = bucket
        cfg["accum"] = len(cfg["shards"][0])
        path = C / ("run_config.json" if full else "perf_config.json")
        save(path, cfg)
        results = {}
        report = dict(
            config=cfg,
            results={},
            details={},
            status="RUNNING",
            kind="Gate 1 confirmation" if full else "disposable 15 steps",
        )
        trials.append(report)
        for name in NAMES:
            errors = run_ddp(name, cfg, True, trial=not full)
            if errors:
                tag = errors[0][0]
                log = (OUT / f"logs/{tag}.log").read_text(errors="replace").lower()
                if "outofmemoryerror" in log or "cuda out of memory" in log:
                    report.update(status="ALLOCATOR_LIMIT", oom_model=name, log=tag + ".log")
                    if full:
                        attempts.append(dict(config=cfg, results=results, reason="OOM"))
                    break
                raise RuntimeError(f"Speed test failed in {tag}")
            data = validate(read(OUT / "dry" / label / name / "done.json"), cfg, 100 if full else 15)
            results[name] = data
            report["results"][name] = summary(data)
            obs = details(label, name)
            report["details"][name] = obs
            assert obs["forward_check"]["status"] == "PASS"
            assert obs["sdpa"]["dtype"] == "torch.bfloat16" and obs["sdpa"]["fused"] and obs["sdpa"]["tf32"]
            if data["min_free_gib"] < 4:
                report.update(status="LOW_HEADROOM")
                break
        else:
            elapsed = sum(1 / d["steady_steps_s"] for d in results.values())
            report.update(status="PASS", pair_seconds=elapsed, relative_time=elapsed / source_sec - 1)
            if full:
                attempts.append(dict(config=cfg, results=results, reason=""))
        save(C / "speed_trials.json", dict(source=baseline, trials=trials))
        return report, results

    # B=8 without recomputation was already rejected at the allocator cap. Keep the global
    # batch and exact permutation while testing the next smaller equal-size partition.
    if base["recompute"]:
        off, _ = trial("test_no_gc", 4, False)
        if off["status"] != "PASS":
            trial("test_no_gc_small", 2, False)
    # Fewer NCCL launches on a shared node. Otherwise identical forward and backward.
    wide, _ = trial("test_bucket512", base["micro_cap"], base["recompute"], 512)
    winner, used = base, source
    choices = [d for d in trials if d["status"] == "PASS" and d["relative_time"] < -0.04]
    if choices:
        x = min(choices, key=lambda v: v["pair_seconds"])["config"]
        best, confirmed = trial("confirmed", x["micro_cap"], x["recompute"], x.get("bucket_mb"), True)
        if best["status"] == "PASS" and best["relative_time"] < 0:
            winner, used = best["config"], confirmed
    save(C / "run_config.json", winner)
    save(C / "attempts.json", attempts)
    evidence = [d["details"] for d in trials if d["status"] == "PASS"]
    assert evidence
    inspection = evidence[-1]["M1"]["forward_check"]
    assert (
        inspection["packed"]
        and inspection["visual_sweeps"] == 1
        and inspection["shared_kv"]
        and inspection["token_count"] == 32
    )
    assert winner["pack"] and read(C / "tail_speed.json")["fp32_max_error"] < 1e-5
    slowdown = used["M0"]["steady_steps_s"] / used["M1"]["steady_steps_s"] - 1
    info = dict(
        utc=now(),
        baseline=baseline,
        trials=trials,
        selected=winner["attempt"],
        layout=winner["shards"][0],
        recompute=winner["recompute"],
        pack=winner["pack"],
        slowdown=slowdown,
        investigate_over_15_percent=slowdown > 0.15,
        projection_and_tail_verified=True,
        ddp=inspection,
        models={k: summary(v) for k, v in used.items()},
        user_update="30 min monitoring. M0, M0 latency, E0a and E0b_N7, paired baseline check, then M1, joint timings and remaining cases.",
        selection="Compare sum of M0 and M1 step times. A >4% improvement on ten warm-excluded steps warrants a fresh 100-step pair, with final selection by measured time and >=4 GiB headroom.",
        estimated_eval_hours=[4, 5],
        estimation_note="Planning assumption for eight cards, not measured. R05 C: 1841.63 s using seven cards. Refresh after first actual 2000.",
        train_hours=sum(d["eta_full_seconds"] / 3600 for d in used.values()),
        train_steps=STEPS,
        train_source_sha256=digest(OUT / "src/train30.py"),
    )
    save(C / "performance.json", info)
    save(C / "dry_pass.json", dict(config=winner, models=used))
    stage("GATE1_PASS", config=winner, slowdown=slowdown)
    assert read(OUT / "zscore_check.json")["status"] == "PASS"
    return winner
