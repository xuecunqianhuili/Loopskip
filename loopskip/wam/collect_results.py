"""Aggregate, Validate, Run Paired Significance Tests & Plot All Results inside results/libero/.

Usage (after running experiments):
    python -m loopskip.wam.collect_results results/libero
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import numpy as np
from scipy.stats import binomtest

matplotlib.use("Agg")
import matplotlib.pyplot as plt


from .eval_libero import wilson_ci95
from .experiment_audit import SUITES as EXPECTED_SUITES, audit_artifacts, required_runs, run_problem, valid_timing


def horizon_score(summary: dict) -> dict:
    """Require the complete, equally weighted LIBERO protocol before declaring success."""
    suites = summary.get("suites", {})
    if set(suites) != set(EXPECTED_SUITES) or any(
        v.get("tasks_completed") != 10 or v.get("trials") != 500 for v in suites.values()
    ):
        return {"status": "incomplete"}
    counts = {name: suites[name]["successes"] for name in EXPECTED_SUITES}
    wins = sum(counts.values())
    return {"status": "complete", "successes": wins, "trials": 2000,
            "suite_percent": {name: count/5 for name, count in counts.items()},
            "macro_percent": wins/20, "meets_98_5": wins >= 1970}


def load_episode_map(run_dir: Path) -> Dict[Tuple[str, int, int], Tuple[str, int]]:
    """Map `(suite, task_id, episode)` -> `(initial_state_sha256, success_int)`."""
    pairs = {}
    for suite in EXPECTED_SUITES:
        for tf in sorted((run_dir / suite).glob("task*.json")):
            data = json.loads(tf.read_text())
            t_id = int(data["task_id"] if "task_id" in data else data["task"])
            for ep in data.get("episodes", []):
                key = (suite, t_id, int(ep["episode"]))
                pairs[key] = (ep.get("initial_state_sha256", ""), int(bool(ep["success"])))
    return pairs


def paired_test(left_dir: Path, right_dir: Path) -> dict:
    left, right = load_episode_map(left_dir), load_episode_map(right_dir)
    common = sorted(set(left).intersection(right))
    if not common or len(common) != len(left) or len(common) != len(right):
        return {"left": left_dir.name, "right": right_dir.name, "status": "episode_set_mismatch"}
    if any(not left[k][0] or not right[k][0] for k in common):
        return {"left": left_dir.name, "right": right_dir.name, "status": "missing_initial_state_hash"}
    mismatched_states = sum(1 for k in common if left[k][0] != right[k][0])
    if mismatched_states:
        return {"left": left_dir.name, "right": right_dir.name, "status": "initial_state_mismatch",
                "initial_state_mismatches": mismatched_states}
    diffs = np.array([left[k][1] - right[k][1] for k in common], dtype=np.float64)
    wins, losses = int((diffs > 0).sum()), int((diffs < 0).sum())
    pval = float(binomtest(wins, wins + losses).pvalue) if (wins + losses) > 0 else 1.0
    rng = np.random.default_rng(42)
    boot = [float(rng.choice(diffs, size=len(diffs), replace=True).mean()) for _ in range(5000)]
    ci = np.quantile(boot, [0.025, 0.975]) * 100.0
    return {
        "left": left_dir.name,
        "right": right_dir.name,
        "paired_episodes": len(common),
        "initial_state_mismatches": mismatched_states,
        "left_success": round(float(np.mean([left[k][1] for k in common])), 4),
        "right_success": round(float(np.mean([right[k][1] for k in common])), 4),
        "diff_pp": round(float(diffs.mean() * 100.0), 3),
        "bootstrap_ci95_pp": [round(float(ci[0]), 3), round(float(ci[1]), 3)],
        "left_only_wins": wins,
        "right_only_wins": losses,
        "mcnemar_exact_p": round(pval, 6),
    }


def load_latency_index(lat_dir: Path) -> Dict[Tuple[str, int], dict]:
    index = {}
    for jf in lat_dir.glob("latency_breakdown.jsonl"):
        for line in jf.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if valid_timing(row):
                index[(str(row["tag"]), int(row["steps"]))] = row
    return index


def plot_contact_waveform(task_json: Path, out_png: Path) -> bool:
    data = json.loads(task_json.read_text())
    eps = [e for e in data.get("episodes", []) if e.get("trace")]
    if not eps:
        return False
    # Prefer a successful episode with rich depth variation
    chosen = max(
        eps,
        key=lambda e: (int(e["success"]), float(np.std([r["mean_action_depth"] for r in e["trace"]]))),
    )
    trace = chosen["trace"]
    steps = [r["physical_step"] for r in trace]
    a_depth = [r["mean_action_depth"] for r in trace]
    v_depth = [r["video_depth"] for r in trace]
    contact = [r["contact_delta"] for r in trace]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, constrained_layout=True)
    ax1.step(steps, a_depth, where="post", label="Action DiT Depth (4..30L)", color="#0f766e", lw=2)
    ax1.step(steps, v_depth, where="post", label="Video Prefill Depth (12/30L)", color="#6366f1", lw=1.5, ls="--")
    ax1.set_ylabel("Active Layers")
    ax1.set_ylim(0, 34)
    ax1.legend(loc="upper left")
    ax1.set_title(f"{data['suite']} / {data['task_name']} (ep={chosen['episode']}, success={chosen['success']})")

    ax2.plot(steps, contact, color="#dc2626", lw=1.6, label="Gripper Contact Delta ||dq_grip||")
    ax2.set_xlabel("Physical Environment Step")
    ax2.set_ylabel("Gripper Transition")
    ax2.legend(loc="upper right")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", default="results/libero", type=Path)
    args = p.parse_args()

    root: Path = args.root
    out_dir = root / "paired_stats_and_plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    lat_index = load_latency_index(root / "latency_3090")
    summaries: List[Tuple[Path, dict]] = []
    for sp in sorted(root.rglob("summary.json")):
        if sp.parent == out_dir:
            continue
        summaries.append((sp.parent, json.loads(sp.read_text())))

    plan = required_runs()
    run_errors = dict.fromkeys(plan, "missing summary")
    routing = {}
    rows = []
    for run_dir, s in summaries:
        if run_dir.name in plan and run_dir.parent.name == plan[run_dir.name]:
            try:
                issue = run_problem(run_dir, s, routing)
            except (KeyError, ValueError, TypeError, OSError) as exc:
                issue = str(exc) or "invalid data"
            if issue:
                run_errors[run_dir.name] = issue
            else:
                del run_errors[run_dir.name]
        ov = s.get("overall", {})
        suites = s.get("suites", {})
        tag = s.get("experiment_tag") or run_dir.name
        steps = int(s.get("steps", 2))
        lat = lat_index.get((tag, steps), {})
        trials = sum(v.get("trials", 0) for v in suites.values())
        successes = sum(v.get("successes", 0) for v in suites.values())
        ci = ov.get("wilson_ci95") or wilson_ci95(successes, trials) or [None, None]
        if run_dir.parent.name == "baselines":
            # Nominal depths follow the upstream execution schedule, not measured telemetry.
            depth = 6 + 6*int(s["action_loops"])
            ov = dict(mean_action_depth=depth, mean_video_depth=30, action_blocks_per_chunk=steps*depth)
        rows.append(
            {
                "category": run_dir.parent.name,
                "experiment_tag": tag,
                "protocol_complete": tag in plan and tag not in run_errors,
                "suite_count": len(suites),
                "mode": s.get("mode", "official"),
                "action_horizon": s.get("action_horizon", 32),
                "executed_actions": s.get("executed_actions", 10),
                "steps": steps,
                "video_mode": s.get("video_mode"),
                "epsilon": json.dumps(s.get("epsilon")),
                "trials_total": ov.get("trials", trials),
                "macro_success": ov.get("macro_success_rate", s.get("average")),
                "spatial_success": suites.get("libero_spatial", {}).get("success_rate"),
                "object_success": suites.get("libero_object", {}).get("success_rate"),
                "goal_success": suites.get("libero_goal", {}).get("success_rate"),
                "long10_success": suites.get("libero_10", {}).get("success_rate"),
                "wilson_ci95_low": ci[0],
                "wilson_ci95_high": ci[1],
                "mean_action_depth": ov.get("mean_action_depth"),
                "mean_video_depth": ov.get("mean_video_depth"),
                "action_blocks_per_chunk": ov.get("action_blocks_per_chunk"),
                "mean_jerk_2nd_mse": ov.get("mean_jerk_2nd_mse"),
                "rollout_chunk_ms": ov.get("observed_rollout_chunk_ms"),
                "isolated_3090_ms": lat.get("mean_total_ms"),
                "isolated_3090_hz": lat.get("chunk_hz"),
                "isolated_video_ms": lat.get("mean_video_prefill_ms"),
                "isolated_action_ms": lat.get("mean_action_denoise_ms"),
                "peak_vram_mb": lat.get("peak_vram_mb"),
            }
        )

    if rows:
        csv_path = out_dir / "master_table.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        # Pareto plot (Success vs Latency or Active Blocks)
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        full = [r for r in rows if r["protocol_complete"] and r["trials_total"] == 2000
                and r["mode"] != "oracle" and r["macro_success"] is not None]
        use_ms = any(r["isolated_3090_ms"] is not None for r in full)
        points = []
        for r in full:
            x_val = r["isolated_3090_ms"] if use_ms else r["rollout_chunk_ms"]
            if x_val is None:
                continue
            points.append((x_val, r["macro_success"] * 100, r["experiment_tag"]))
        frontier = []
        for x, y, label in sorted(points, key=lambda p: (p[0], -p[1])):
            ax.scatter(x, y, color="#34768a", s=35)
            if not frontier or y > frontier[-1][1]:
                frontier.append((x, y))
                ax.annotate(label, (x, y), xytext=(3, 5), textcoords="offset points", fontsize=8)
        if frontier:
            ax.plot(*zip(*frontier), color="#147353", lw=1.3)
        else:
            ax.text(.5, .5, "Awaiting complete LIBERO-40 runs", transform=ax.transAxes, ha="center")
        ax.set_xlabel("Isolated 3090 latency (ms/chunk)" if use_ms else "Observed rollout latency (ms/chunk)")
        ax.set_ylabel("LIBERO-40 Macro Success Rate (%)")
        if points:
            ax.set_ylim(max(0, min(y for _, y, _ in points) - 2), 102)
        ax.grid(True, alpha=0.25)
        fig.savefig(out_dir / "pareto_frontier.png", dpi=180)
        plt.close(fig)

    # Automatic paired comparisons against full Gear-6 references of matching step count
    def protocol(s):
        return (s.get("action_horizon", 32), s.get("executed_actions", 10), int(s.get("steps", 2)),
                tuple(sorted(s.get("suites", {}))), s.get("overall", {}).get("trials"))

    refs_by_steps = {
        protocol(s): d
        for d, s in summaries
        if str(s.get("mode")) == "6" and s.get("video_mode") in ("full30", "auto")
    }
    paired_results = []
    for run_dir, s in summaries:
        st = protocol(s)
        if st in refs_by_steps and run_dir != refs_by_steps[st]:
            paired_results.append(paired_test(run_dir, refs_by_steps[st]))
    by_tag = {d.name: (d, s) for d, s in summaries}
    scores = {}
    for prefix, h, executed in (("h8_e8_", 8, 8), ("", 32, 10)):
        tag = prefix + "joint2d_dual_balanced_n2"
        s = by_tag.get(tag, (None, {}))[1]
        key = f"{h}/{executed}"
        if not s:
            scores[key] = {"status": "pending"}
        elif tag in run_errors:
            scores[key] = {"status": "incomplete", "reason": run_errors[tag]}
        elif (s.get("action_horizon"), s.get("executed_actions"), s.get("mode"), s.get("steps"),
              s.get("video_mode"), s.get("epsilon")) != (h, executed, "router", 2, "auto", [0.08, 0.16]):
            scores[key] = {"status": "protocol_mismatch"}
        else:
            scores[key] = horizon_score(s)
    (out_dir / "horizon_comparison.json").write_text(json.dumps(scores, indent=2))
    for name, (d, s) in by_tag.items():
        if name.startswith("h8_e8_") and name[6:] in by_tag:
            ref, other = by_tag[name[6:]]
            if protocol(s)[2:] == protocol(other)[2:]:
                paired_results.append(paired_test(d, ref))
    (out_dir / "paired_comparisons.json").write_text(json.dumps(paired_results, indent=2))

    # Render waveform plots for dynamic routing runs
    waveforms = []
    for tf in sorted((root / "dynamic_routing").rglob("libero_10/task00.json")):
        png = out_dir / f"waveform_{tf.parents[1].name}_libero10_task00.png"
        if plot_contact_waveform(tf, png):
            waveforms.append(str(png))

    audit = {
        "completed_runs_found": len(rows),
        "latency_entries_found": len(lat_index),
        "paired_comparisons_computed": sum("mcnemar_exact_p" in r for r in paired_results),
        "closed_loop_routing": routing,
        "waveforms_plotted": waveforms,
        **audit_artifacts(root, run_errors, lat_index, paired_results),
    }
    (out_dir / "audit_status.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
