"""Numerical gates on completed benchmark reports; missing evidence stays pending."""
import argparse
import json
from pathlib import Path


def group_metrics(path, policy, group):
    if not path:
        return None
    rows = [r for r in json.loads(Path(path).read_text()) if r["policy"] == policy and r["group"] == group]
    if not rows or any(r["errors"] or r["success_rate"] is None for r in rows):
        return None
    return {"success": sum(r["success_rate"] for r in rows) / len(rows),
            "depth": sum(r["mean_selected_depth"] for r in rows) / len(rows),
            "tasks": sorted(r["task"] for r in rows)}


def compare(a, b, predicate):
    if a is None or b is None or a["tasks"] != b["tasks"]:
        return "pending"
    return "pass" if predicate(a, b) else "fail"


def main():
    p = argparse.ArgumentParser()
    for key in ("baseline12", "elastic", "oracle", "dynamic", "skip", "loop", "latency"):
        p.add_argument(f"--{key}")
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=4)
    args = p.parse_args()
    base = group_metrics(args.baseline12, "gear3", "easy")
    shallow = group_metrics(args.elastic, "gear1", "easy")
    deep = group_metrics(args.elastic, "gear6", "hard")
    single = group_metrics(args.elastic, "gear3", "hard")
    report = {"gate1_shallow_retains_95_percent": compare(shallow, base, lambda a, b: a["success"] >= .95 * b["success"]),
              "gate1_loop_gain_5_percentage_points": compare(deep, single, lambda a, b: a["success"] - b["success"] >= .05),
              "gate2": {}, "gate3": {},
              "physical_phase_alignment": "pending: inspect trace against video/contact evidence; depth alone cannot establish alignment"}
    latency = json.loads(Path(args.latency).read_text()) if args.latency else None
    speeds = {r["policy"]: r["mean_ms"] for r in latency["results"] if r["steps"] == args.steps} if latency else {}
    report["gate3"]["speedup_vs_gear6_2point5x"] = "pending" if not all(k in speeds for k in ("gear6", "router")) else ("pass" if speeds["gear6"] / speeds["router"] >= 2.5 else "fail")
    for group in ("easy", "hard"):
        full = group_metrics(args.elastic, "gear6", group)
        oracle = group_metrics(args.oracle, "oracle", group)
        dynamic = group_metrics(args.dynamic, "router", group)
        report["gate2"][group] = compare(oracle, full, lambda a, b: a["success"] >= b["success"] - .02 and a["depth"] <= 14)
        report["gate3"][f"{group}_retains_deep"] = compare(dynamic, full, lambda a, b: a["success"] >= b["success"] - .02)
        for family in ("skip", "loop"):
            other = group_metrics(getattr(args, family), "router", group)
            report["gate3"][f"{group}_accuracy_vs_{family}"] = compare(dynamic, other, lambda a, b: a["success"] >= b["success"])
    report["pareto_dominance"] = "pending: compare matched K/device/precision isolated latency files for all router families; success and depth proxies alone are insufficient"
    report["interpretation"] = "Engineering gate point estimates, not significance tests. Use paired episodes and confidence intervals before research claims."
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

