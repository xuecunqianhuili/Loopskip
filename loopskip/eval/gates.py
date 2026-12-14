import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def evaluate(rows, identity, baseline, steps, joint_name="joint", skip_name="skip", loop_name="loop",
             speedup_target=3.5):
    entries = [row for row in rows if int(row["steps"]) == steps and row["identity"] in (identity, baseline)]
    tasks = {row["task"] for row in entries}
    if not entries or {row["group"] for row in entries} != {"easy", "hard"}:
        return {"incomplete": "Need both easy and hard tasks"}

    def metric(mode, column="success", group=None):
        selected = [row for row in entries if row["identity"] == (baseline if mode == "static12" else identity)
                    and row["mode"] == ("3" if mode == "static12" else mode)]
        if len(selected) != len(tasks) or {row["task"] for row in selected} != tasks:
            raise ValueError(f"Missing or duplicate tasks for {mode}")
        if any(not row[column] for row in selected):
            raise ValueError(f"Missing {column} for {mode}")
        return mean(float(row[column]) for row in selected if not group or row["group"] == group)

    results = {}
    try:
        easy = metric("static12", group="easy")
        gain = metric("6", group="hard") - metric("3", group="hard")
        results["gate1"] = dict(hard_gain_pp=100 * gain, easy_static12=easy,
                                passed=easy > 0 and metric("1", group="easy") >= 0.95 * easy and gain >= 0.05)
    except ValueError as error:
        results["gate1"] = dict(incomplete=str(error))
    try:
        deep = metric("6")
        results["gate2"] = {mode: dict(depth=metric(mode, "mean_depth"), gap_pp=(metric(mode) - deep) * 100,
                                      passed=deep > 0 and metric(mode) >= deep - 0.02
                                      and metric(mode, "mean_depth") <= limit)
                            for mode, limit in (("oracle", 12), (joint_name, 13))}
    except ValueError as error:
        results["gate2"] = dict(incomplete=str(error))
    try:
        hardware = {(row["device"], row["backend"]) for row in entries
                    if row["mode"] in (joint_name, skip_name, loop_name, "6") and row["profile_ms"]}
        if len(hardware) != 1:
            raise ValueError("Expected matching latency device and backend")
        speedup = metric("6", "profile_ms", "easy") / metric(joint_name, "profile_ms", "easy")
        dominates = {}
        for label, mode in (("skip", skip_name), ("loop", loop_name)):
            gain = metric(joint_name) - metric(mode)
            saved = metric(mode, "profile_ms") - metric(joint_name, "profile_ms")
            dominates[label] = gain >= 0 and saved >= 0 and (gain > 0 or saved > 0)
        jerk_delta = metric(joint_name, "jerk") - metric("6", "jerk")
        hard_gap = metric(joint_name, group="hard") - metric("6", group="hard")
        results["gate3"] = dict(easy_speedup=speedup, speedup_target=speedup_target, dominates=dominates,
                                second_difference_delta=jerk_delta, hard_gap_pp=hard_gap * 100,
                                hardware=list(hardware)[0],
                                passed=all(dominates.values()) and speedup >= speedup_target and hard_gap >= -0.02
                                and jerk_delta <= 0 and metric("6", group="hard") > 0)
    except ValueError as error:
        results["gate3"] = dict(incomplete=str(error))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("elastic")
    parser.add_argument("--static12")
    parser.add_argument("--joint", default="joint")
    parser.add_argument("--skip", default="skip")
    parser.add_argument("--loop", default="loop")
    parser.add_argument("--speedup-target", type=float, default=3.5)
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 2, 4])
    args = parser.parse_args()
    with args.csv.open() as source:
        records = list(csv.DictReader(source))
    print(json.dumps({
        steps: evaluate(records, args.elastic, args.static12, steps,
                        args.joint, args.skip, args.loop, args.speedup_target)
        for steps in args.steps
    }, indent=2))
