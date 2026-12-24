import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot


def report(root, latency):
    profiles = {}
    if latency:
        for line in latency.read_text().splitlines():
            row = json.loads(line)
            key = row["identity"], row["steps"], row["router"] or row["mode"]
            profiles[key] = row
    rows = []
    groups = defaultdict(list)
    for path in sorted(root.rglob("summary.json")):
        summary = json.loads(path.read_text())
        key = summary["identity"], summary["options"]["steps"], summary["mode"]
        profile = profiles.get(key, {})
        task = summary["task"]
        timing = profile.get("task_ms", {}).get(task) if "task_ms" in profile else profile.get("ms")
        easy = task in ("can", "lift") or summary["suite"] == "libero_spatial"
        group = "easy" if easy else "hard"
        with path.with_name("episodes.jsonl").open() as source:
            jerk = [row["jerk"] for row in map(json.loads, source) if row["jerk"] is not None]
        rows.append(dict(identity=key[0], regime=summary["regime"], steps=key[1], mode=key[2], task=task, group=group,
                         episodes=summary["episodes"], params=summary["params"], success=summary["success"],
                         mean_depth=summary["depth"], blocks_per_chunk=key[1] * summary["depth"],
                         selected_block_gflops=summary.get("selected_block_gflops"),
                         rollout_ms=summary["ms"], profile_ms=timing, hz=1000 / timing if timing else None,
                         backend=profile.get("backend"), device=profile.get("device"),
                         jerk=float(np.mean(jerk)) if jerk else None))
        groups[key, group].append(rows[-1])
    if not rows:
        raise ValueError("No rollouts found")
    with (root / "results.csv").open("w") as output:
        writer = csv.DictWriter(output, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    figure, axes = pyplot.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for group, axis in zip(("easy", "hard"), axes):
        points = []
        for (key, difficulty), values in groups.items():
            if group != difficulty or key[2] == "oracle":
                continue
            if latency and any(row["profile_ms"] is None for row in values):
                continue
            elapsed = np.mean([row["profile_ms" if latency else "rollout_ms"] for row in values])
            success = np.mean([row["success"] for row in values])
            axis.scatter(elapsed, success)
            axis.annotate(f"{key[2]} K{key[1]} {key[0][:5]}", (elapsed, success), fontsize=8)
            points.append((elapsed, success))
        best, frontier = -1, []
        for elapsed, success in sorted(points, key=lambda pair: (pair[0], -pair[1])):
            if success > best:
                frontier.append((elapsed, success))
                best = success
        if frontier:
            axis.plot(*zip(*frontier), lw=1, color="grey", linestyle="--")
        axis.set(title=group, xlabel="Profile ms/chunk" if latency else "Rollout ms/chunk",
                 ylabel="Mean task success", ylim=(-0.05, 1.05))
    figure.savefig(root / "pareto.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--latency", type=Path)
    args = parser.parse_args()
    report(args.root, args.latency)
