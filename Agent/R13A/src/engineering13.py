"""Read only signed self-test records, including rejected runs. Do not compute any scores."""

from ledger import OUT, ROUTES, load, seal, sha, rowfile, logid, sample, check
from report13 import gate, compare, Drift
import sys, json, statistics
import numpy as np


def build(bench, sig):
    root = OUT / "checks" / bench / sig
    basis = OUT / "plans" / bench / sig
    log = OUT / "logs" / bench / sig
    result = dict(
        scored=False,
        benchmark=bench,
        signature=sig,
        tasks=[],
        latency_ms={},
        cold=[],
        raw_pairs=[],
    )
    try:
        gate(bench, sig)
        result["gate"] = "READY"
    except Drift as exc:
        result.update(gate="UNSTABLE", first_difference=str(exc))
    data = [load(root / f"step0/{c}.json") for c in sample(bench)]
    episodes = []
    for step in data:
        proof = step["proof"]
        cell = step["trial"]["cell"]
        cmd = load(rowfile(root, "C", cell, 0, 1))["commands"][0]
        ref = proof["paths"]["C"]
        io = ref["io"]
        keys = [
            "prompt",
            "text",
            "text_mask",
            "prepared_image",
            "state",
            "proprio",
            "noise",
            "normalized",
            "physical",
            "times",
            "deltas",
            "velocity/0",
            "update/0",
        ]
        item = dict(
            trial=step["trial"],
            scene=load(basis / "selftest" / (logid(cell, 0) + ".json")),
            io=io,
            first_native_command=cmd,
            policy={k: ref["evidence"][k] for k in keys},
            byte_equal=proof["byte_equal"],
            empty_deletion_A=proof["empty_deletion_A"],
            traces={k: v["trace_sha256"] for k, v in proof["paths"].items()},
        )
        if bench == "gr1":
            item["raw_stages"] = load(root / "render" / f"{cell}-all-None/0000.json")
        result["tasks"].append(item)
    for route in ROUTES:
        lat = np.concatenate([s["latency"][route]["samples_ms"] for s in data])
        result["latency_ms"][route] = dict(
            n=len(lat),
            mean=float(np.mean(lat)),
            p50=float(np.median(lat)),
            p95=float(np.percentile(lat, 95)),
        )
        for cell in sample(bench):
            try:
                result["cold"].append(compare(root, route, cell))
            except Drift as exc:
                result["cold"].append(
                    dict(route=route, cell=cell, equal=False, reason=str(exc))
                )
            episodes.extend(rowfile(root, route, cell, 0, i) for i in (1, 2))
            if bench == "gr1":
                a, b = [
                    [
                        load(f)
                        for f in sorted(
                            (root / "render" / f"{cell}-{route}-{i}").glob("*.json")
                        )
                    ]
                    for i in (1, 2)
                ]
                diff = {
                    k: [
                        x["control"]
                        for x, y in zip(a, b)
                        if x["frame"][k] != y["frame"][k]
                    ]
                    for k in a[0]["frame"]
                }
                result["raw_pairs"].append(
                    dict(
                        cell=cell,
                        route=route,
                        n_a=len(a),
                        n_b=len(b),
                        different_at_control=diff,
                    )
                )
    pre, post = [load(root / f"{name}.json") for name in ("interrupted", "resumed")]
    check(
        pre["hash"] == post["hash"] == sha(episodes[0]) and pre["pid"] != post["pid"],
        "resume error",
    )
    result["resume"] = dict(before=pre, after=post)
    trials = [load(f) for f in episodes]
    check(len(episodes) == len(set(episodes)) == 16, "cold count")
    sessions = list(log.glob("cold-*.gpu.jsonl"))
    begin = min(int(f.name.split(".gpu")[0].split("-")[-1]) for f in sessions)
    wall = (max(f.stat().st_mtime_ns for f in episodes) - begin) / 1e9
    telemetry = [
        json.loads(line) for f in sessions for line in f.read_text().splitlines()
    ]
    check(
        all(x["uuid"] == data[0]["trial"]["device"]["uuid"] for x in telemetry),
        "mixed hardware",
    )
    result["measurements"] = dict(
        cold_trials=len(trials),
        planning_requests=sum(t["queries"] for t in trials),
        issued_controls=sum(t["steps"] for t in trials),
        control_wall_s=sum(t["episode_s"] for t in trials),
        planning_s=sum(t["planning_s"] for t in trials),
        wall_to_last_commit_s=wall,
        cold_trials_per_hour=len(trials) * 3600 / wall,
        samples=len(telemetry),
        reserved_MiB=max(t["peak_reserved_mib"] for t in trials),
        NVML_process_group_peak_MiB=max(
            sum(t["process_mib"].values()) for t in telemetry
        ),
        card_min_free_MiB=min(t["free_MiB"] for t in telemetry),
        shared_gpu_util_mean_pct=statistics.mean(t["util"] for t in telemetry),
    )
    seal(OUT / "review" / f"{bench}_engineering_{sig}.json", result)
    print(bench, sig, result["gate"])
    print(result["measurements"], result["latency_ms"])
    print(result["raw_pairs"])
    print(result["resume"])


if __name__ == "__main__":
    build(*sys.argv[1:])
