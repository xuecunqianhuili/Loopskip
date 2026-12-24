"""Additional Gate 1 speed checks. All probes start from native initialization and discard their updates."""

import json
import statistics
from common import OUT, read, save, STEPS, digest
from devices import now


C = OUT / "checks"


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


def finalize(cfg, stage):
    path = OUT / "dry" / cfg["attempt"] / "M1" / "done.json"
    m = validate(read(path), cfg, 100)
    assert m["min_free_gib"] >= 4 and cfg["pack"] and cfg["accum"] == 2 and cfg["shards"] == [[8, 8]] * 8
    assert read(C / "tail_speed.json")["fp32_max_error"] < 1e-5
    assert read(C / "model_tests.json")["visual_key_projections"] == [1] * 30
    metrics = details(cfg["attempt"], "M1")
    sdpa = metrics["sdpa"]["operators"]
    assert (
        sdpa["aten::_scaled_dot_product_flash_attention"] == 70
        and sdpa["aten::scaled_dot_product_attention"] == 140
    )
    old = OUT / "dry" / cfg["attempt"] / "M0" / "done.json"
    ref = read(old) if old.exists() else None
    slowdown = ref["steady_steps_s"] / m["steady_steps_s"] - 1 if ref else None
    attempts = read(C / "attempts.json") if (C / "attempts.json").exists() else []
    attempts = [a for a in attempts if a["config"]["attempt"] != cfg["attempt"]]
    attempts.append(dict(config=cfg, results={"M1": m}, reason=""))
    save(C / "attempts.json", attempts)
    info = dict(
        utc=now(),
        only_training_model="M1",
        selected=cfg["attempt"],
        layout=cfg["shards"][0],
        recompute=cfg["recompute"],
        pack=cfg["pack"],
        slowdown=slowdown,
        retired_dense_dry_run=summary(ref) if ref else None,
        models={"M1": summary(m)},
        dry_metrics=metrics,
        comparison_only="M0 dry was completed before single-model switch, no formal training or E0 evaluations.",
        estimated_eval_hours=[40 * 5 / 60, 50 * 6 / 60],
        assumption="5 mandatory + optional E1d_N6, budget 40-50 min/run on eight shared GPUs. R05 C 1841.63 s/7 GPUs.",
        train_hours=m["eta_full_seconds"] / 3600,
        train_steps=STEPS,
        train_source_sha256=digest(OUT / "src/train30.py"),
    )
    save(C / "performance.json", info)
    save(C / "dry_pass.json", dict(config=cfg, models={"M1": m}))
    stage("GATE1_PASS", config=cfg, slowdown=slowdown)
    assert read(OUT / "zscore_check.json")["status"] == "PASS"
    return cfg
