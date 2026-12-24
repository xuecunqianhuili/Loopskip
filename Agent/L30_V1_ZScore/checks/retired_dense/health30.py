"""Validate two complete Dense runs and their shared training lineage before starting Loop."""

import math
import csv
from common import OUT, CASES, STEPS, STATS, read, save, digest
from analysis30 import collect, pair
from devices import now

BASE = ("E0a", "E0b_N7")


def success_check(wins, rule):
    z = 1.95996398454
    n = 2000
    p = wins / n
    lcb = (p + z * z / (2 * n) - z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / (1 + z * z / n)
    accepted = lcb > 0.5 if rule == "wilson50" else p >= float(rule)
    return dict(wins=wins, trials=n, rate=p, wilson95_lower=lcb, accepted=accepted)


def check():
    rule = read(OUT / "src/baseline_rule.json")["rule"]
    checkpoint = read(OUT / "training/M0/done.json")
    assert checkpoint["step"] == STEPS and checkpoint["finite"] and checkpoint["unused"] == []
    sha = checkpoint["ema_sha256"]
    assert digest(checkpoint["ema_path"]) == sha
    with (OUT / "train_metrics.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == "M0"]
    assert [int(r["step"]) for r in rows] == [1] + list(range(10, STEPS + 1, 10))
    assert all(
        math.isfinite(float(r[k])) for r in rows for k in ("loss_total", "loss_k1", "grad_norm", "wall_s")
    )
    result = {}
    rec = {}
    for label in BASE:
        score, episodes = collect(label)
        assert score["trials"] == score["hashes"] == len(episodes) == 2000 and score["sqlite_checked"] == 40
        cfg = score["config"]
        assert cfg["sha256"] == sha and cfg["stats"] == read(STATS)["sha256"]
        assert (cfg["name"], cfg["K"], cfg["N"]) == CASES[label]
        assert score["requests_s"] > 0 and score["wall_s"] > 0
        assert sum(v["successes"] for v in score["suites"].values()) == score["successes"]
        result[label] = dict(
            **success_check(score["successes"], rule),
            all_suites_have_success=all(v["successes"] > 0 for v in score["suites"].values()),
            valid=2000,
            task_sqlites=40,
            wall_s=score["wall_s"],
            mean_batch=score["mean_batch"],
        )
        rec[label] = episodes
    overall = pair(rec[BASE[1]], rec[BASE[0]])
    long = pair(rec[BASE[1]], rec[BASE[0]], True)
    ok = (
        all(v["accepted"] and v["all_suites_have_success"] for v in result.values())
        and overall["paired"] == 2000
        and long["paired"] == 500
        and overall["unmatched"] == 0
    )
    record = dict(
        status="PASS" if ok else "BLOCKED",
        utc=now(),
        ema_sha256=sha,
        success_rule=rule,
        results=result,
        overall_N7_vs_N5=overall,
        long_N7_vs_N5=long,
        training_rows=len(rows),
        normal_failures_preserved=True,
    )
    save(OUT / "checks/baseline_health.json", record)
    return ok
