"""Collect formal wall time from the first eligible launch to the final verified commit."""

import json, statistics, time
from ledger import OUT, TOTAL, seal, check, runroot


def snapshot(bench, sig, route, root):
    traces = list((OUT / "logs" / bench / sig).glob(f"full-{route}-*.gpu.jsonl"))
    first = min(
        (int(f.name.split(".gpu.")[0].split("-")[-1]) for f in traces), default=None
    )
    records = list((root / route).glob("*.json"))
    complete = len(records) == TOTAL[bench]
    end = (
        max((r.stat().st_mtime_ns for r in records), default=0)
        if complete
        else time.time_ns()
    )
    wall = (end - first) / 1e9 if first and end > first else None
    return dict(
        bench=bench,
        sig=sig,
        route=route,
        expected=TOTAL[bench],
        episodes=len(records),
        first_launch_ns=first,
        wall_including_interruptions_s=wall,
        episodes_h=3600 * len(records) / wall if wall else None,
    ), traces


def finalize(bench, sig, route):
    root = runroot(bench, sig, "full")
    summary, traces = snapshot(bench, sig, route, root)
    check(
        summary["episodes"] == summary["expected"] and summary["episodes_h"],
        "missing launch history",
    )
    by_uuid = {}
    for trace in traces:
        with trace.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    break
                point = json.loads(line)
                entry = by_uuid.setdefault(
                    point["uuid"], dict(peak_MiB=0, free_MiB=[], util=[], sm=[])
                )
                entry["peak_MiB"] = max(
                    entry["peak_MiB"], sum(point["process_mib"].values())
                )
                entry["free_MiB"].append(point["free_MiB"])
                entry["util"].append(point["util"])
                readings = [
                    q["sm_pct"]
                    for q in point.get("process_sm", {}).values()
                    if q["sm_pct"] is not None
                ]
                if readings:
                    entry["sm"].append(sum(readings))
    summary["gpu"] = {
        u: dict(
            n_samples=len(s["util"]),
            group_peak_MiB=s["peak_MiB"],
            min_free_MiB=min(s["free_MiB"]),
            shared_util_mean_pct=statistics.mean(s["util"]),
            valid_sm_samples=len(s["sm"]),
            sum_of_process_sm_mean_pct=statistics.mean(s["sm"]) if s["sm"] else None,
        )
        for u, s in by_uuid.items()
    }
    seal(root / f"throughput-{route}.json", summary)
    return summary
