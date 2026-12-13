"""Summarize completed episodes; never treat missing/error episodes as success."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import numpy as np


def wilson(successes, n):
    if not n:
        return None, None
    z, p = 1.96, successes / n
    center = (p + z*z / (2*n)) / (1 + z*z/n)
    delta = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return center - delta, center + delta


def summarize(root):
    grouped = defaultdict(list)
    for path in Path(root).glob("task*_ep*.json"):
        row = json.loads(path.read_text())
        grouped[(row["policy"], row.get("task", f"task{row['task_id']}"))].append(row)
    rows = []
    for (policy, task), records in sorted(grouped.items()):
        valid = [r for r in records if r["error"] is None]
        successes = sum(r["success"] for r in valid)
        low, high = wilson(successes, len(valid))
        rows.append({"policy": policy, "task": task, "group": valid[0]["group"] if valid else "unknown", "episodes": len(records),
                     "errors": len(records) - len(valid), "successes": successes,
                     "success_rate": successes / len(valid) if valid else None, "ci95_low": low, "ci95_high": high,
                     **{k: float(np.mean([r[k] for r in valid if r[k] is not None])) if any(r[k] is not None for r in valid) else None
                        for k in ("mean_selected_depth", "mean_chunk_ms", "action_second_difference_mse", "action_third_difference_mse")}})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("rollouts")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    rows = summarize(args.rollouts)
    if not rows:
        raise SystemExit("No rollout records; cannot produce success-rate results")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    with (out / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for row in rows:
        if row["success_rate"] is None or row["policy"] == "oracle":
            continue
        ax.scatter(row["mean_chunk_ms"], row["success_rate"] * 100)
        ax.annotate(f"{row['task']}:{row['policy']}", (row["mean_chunk_ms"], row["success_rate"] * 100), fontsize=7)
    ax.set(xlabel="Observed rollout policy latency (ms/chunk; use profiler for isolated latency)", ylabel="Success (%)", ylim=(0, 105))
    fig.savefig(out / "success_latency.png", dpi=180)
    plt.close(fig)
    print(out / "summary.csv")


if __name__ == "__main__":
    main()
