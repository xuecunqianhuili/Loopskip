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


EXPECTED_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def load_episode_map(run_dir: Path) -> Dict[Tuple[str, int, int], Tuple[str, int]]:
    """Map `(suite, task_id, episode)` -> `(initial_state_sha256, success_int)`."""
    pairs = {}
    for suite in EXPECTED_SUITES:
        for tf in sorted((run_dir / suite).glob("task*.json")):
            data = json.loads(tf.read_text())
            t_id = int(data["task_id"])
            for ep in data.get("episodes", []):
                key = (suite, t_id, int(ep["episode"]))
                pairs[key] = (ep.get("initial_state_sha256", ""), int(bool(ep["success"])))
    return pairs


def paired_test(left_dir: Path, right_dir: Path) -> dict:
    left, right = load_episode_map(left_dir), load_episode_map(right_dir)
    common = sorted(set(left).intersection(right))
    if not common:
        return {"status": "no_overlapping_episodes"}
    mismatched_states = sum(
        1 for k in common if left[k][0] and right[k][0] and left[k][0] != right[k][0]
    )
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
    for jf in sorted(lat_dir.glob("*.jsonl")):
        for line in jf.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            index[(str(row.get("tag") or row["mode"]), int(row["steps"]))] = row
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

    rows = []
    for run_dir, s in summaries:
        ov = s.get("overall", {})
        suites = s.get("suites", {})
        tag = s.get("experiment_tag") or run_dir.name
        steps = int(s.get("steps", 2))
        lat = lat_index.get((tag, steps)) or lat_index.get((str(s.get("mode")), steps)) or {}
        rows.append(
            {
                "category": run_dir.parent.name,
                "experiment_tag": tag,
                "mode": s.get("mode"),
                "steps": steps,
                "video_mode": s.get("video_mode"),
                "epsilon": json.dumps(s.get("epsilon")),
                "trials_total": ov.get("trials"),
                "macro_success": ov.get("macro_success_rate"),
                "spatial_success": suites.get("libero_spatial", {}).get("success_rate"),
                "object_success": suites.get("libero_object", {}).get("success_rate"),
                "goal_success": suites.get("libero_goal", {}).get("success_rate"),
                "long10_success": suites.get("libero_10", {}).get("success_rate"),
                "wilson_ci95_low": (ov.get("wilson_ci95") or [None, None])[0],
                "wilson_ci95_high": (ov.get("wilson_ci95") or [None, None])[1],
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
        use_ms = any(r["isolated_3090_ms"] is not None for r in rows)
        for r in rows:
            if r["mode"] == "oracle" or r["macro_success"] is None:
                continue
            x_val = r["isolated_3090_ms"] if use_ms else (r["rollout_chunk_ms"] or r["action_blocks_per_chunk"])
            if x_val is None:
                continue
            ax.scatter(x_val, r["macro_success"] * 100.0, s=45)
            ax.annotate(f"{r['experiment_tag']}(N={r['steps']})", (x_val, r["macro_success"] * 100.0), fontsize=7.5)
        ax.set_xlabel("Isolated 3090 Latency (ms/chunk)" if use_ms else "Observed Latency (ms) / Blocks")
        ax.set_ylabel("LIBERO-40 Macro Success Rate (%)")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.25)
        fig.savefig(out_dir / "pareto_frontier.png", dpi=180)
        plt.close(fig)

    # Automatic paired comparisons against full Gear-6 references of matching step count
    refs_by_steps = {
        int(s.get("steps", 2)): d
        for d, s in summaries
        if str(s.get("mode")) == "6" and s.get("video_mode") in ("full30", "auto")
    }
    paired_results = []
    for run_dir, s in summaries:
        st = int(s.get("steps", 2))
        if st in refs_by_steps and run_dir != refs_by_steps[st]:
            paired_results.append(paired_test(run_dir, refs_by_steps[st]))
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
        "paired_comparisons_computed": len(paired_results),
        "waveforms_plotted": waveforms,
        "missing_checklist": [
            cat
            for cat in ("baselines", "static_gears", "dynamic_routing", "latency_3090")
            if not any((root / cat).rglob("*.json*"))
        ],
    }
    (out_dir / "audit_status.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
