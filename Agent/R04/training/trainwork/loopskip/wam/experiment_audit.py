"""Check the LIBERO return checklist against files, separately from any live job."""
import json
import math
from pathlib import Path

import yaml

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SCALES = {"tight": [0.04, 0.08], "balanced": [0.08, 0.16], "fast": [0.14, 0.28], "ultrafast": [0.22, 0.40]}
FAMILIES = ("state", "skip", "loop")


def required_runs():
    """Directory and tag for 24 full runs, 4 quick checks and 4 additional 8/8 runs."""
    runs = {
        "baselines": ["teacher_loopedwam_n10", *[f"loopedwam_e_ka{k}_n2" for k in (1, 2, 4)]],
        "static_gears": [f"static_g{g}_n2" for g in range(7)],
        "dynamic_routing": [
            *[f"joint2d_dual_{name}_n2" for name in SCALES],
            "joint2d_dual_balanced_n5", "joint2d_dual_balanced_n10",
            *[f"{family}_full30_n2" for family in FAMILIES], "oracle_n2",
        ],
        "ablations": ["ablation_action_only_full30_n2", "ablation_discrete_ce_router_n2",
                      "ablation_rolling_noise_n2"],
    }
    runs["static_gears"] += [f"quick_static_g{g}_n2" for g in (1, 3, 6)]
    runs["dynamic_routing"].append("quick_joint2d_dual_balanced_n2")
    runs["static_gears"] += [f"h8_e8_static_g{g}_n2" for g in (1, 6)]
    runs["dynamic_routing"] += [f"h8_e8_joint2d_dual_{s}_n2" for s in ("balanced", "fast")]
    return {tag: group for group, tags in runs.items() for tag in tags}


def required_timings():
    return {
        *(f"static_g{g}_n{n}" for g in range(7) for n in (2, 5, 10)),
        *(f"static_g{g}_fast12_n2" for g in range(4)),
        *(f"joint2d_dual_{s}_n{n}" for s in SCALES for n in (2, 5, 10)),
        *(f"{f}_full30_n2" for f in FAMILIES), "ablation_action_only_full30_n2",
    }


def valid_timing(row):
    fields = ("mean_total_ms", "p50_total_ms", "p95_total_ms", "chunk_hz", "mean_vae_ms",
              "mean_video_prefill_ms", "mean_router_ms", "mean_action_denoise_ms", "peak_vram_mb")
    return (row.get("gpu_name") == "NVIDIA GeForce RTX 3090" and row.get("batch_size") == 1
            and row.get("action_horizon") == 32 and row.get("executed_actions") == 10
            and all(isinstance(row.get(k), (float, int)) and math.isfinite(row[k]) and row[k] >= 0 for k in fields)
            and row["mean_total_ms"] > 0 and row["chunk_hz"] > 0
            and row.get("runs") == 100 and row.get("warmup") == 20
            and row.get("steps") in (2, 5, 10)
            and len(row.get("gear_histogram", [])) == 7
            and all(type(n) is int and n >= 0 for n in row["gear_histogram"])
            and sum(row["gear_histogram"]) == row["runs"] * row["steps"])


def run_problem(folder: Path, s: dict, routing=None):
    """Return the first discrepancy in one required run, including the underlying task files."""
    tag = folder.name
    quick = tag.startswith("quick_")
    suites = ("libero_spatial", "libero_10") if quick else SUITES
    trials = 20 if quick else 50
    official = folder.parent.name == "baselines"
    h, stride = (8, 8) if tag.startswith("h8_e8_") else (32, 10)
    steps = int(tag.rsplit("_n", 1)[1])
    if set(s.get("suites", {})) != set(suites) or s.get("steps") != steps or s.get("seed") != 42:
        return "suite, denoising step or seed mismatch"
    if official:
        loops = int(tag.split("_ka")[1][0]) if "_ka" in tag else 4
        if s.get("action_loops") != loops:
            return "incorrect action loops"
    else:
        if (s.get("action_horizon"), s.get("executed_actions")) != (h, stride):
            return "incorrect horizon"
        mode = tag.split("static_g")[1][0] if "static_g" in tag else ("oracle" if tag == "oracle_n2" else "router")
        video = "auto" if "joint2d_dual" in tag or "discrete" in tag or "rolling" in tag else "full30"
        decision = "classify" if "discrete" in tag else "error_threshold"
        if (s.get("mode"), s.get("video_mode"), s.get("decision_mode"), s.get("fixed_noise")) != (
                mode, video, decision, "rolling" not in tag):
            return "incorrect action, video, routing or noise mode"
        if mode == "router":
            family = next((f for f in FAMILIES if tag.startswith(f+"_")), "joint")
            scale = next((key for key in SCALES if f"_{key}_" in tag), "balanced")
            if Path(s.get("router") or "").stem != family or s.get("epsilon") != SCALES[scale]:
                return "incorrect router or threshold"
    total = 0
    depths = (4, 6, 9, 12, 18, 24, 30)
    histogram = [0] * len(depths)
    plans = fast = gate_calls = 0
    for suite in suites:
        wins = 0
        for i in range(10):
            path = folder / suite / (f"task{i}.json" if official else f"task{i:02d}.json")
            if not path.is_file():
                return f"missing {suite}/{path.name}"
            task = json.loads(path.read_text())
            episodes = task.get("episodes", [])
            if (task.get("suite") != suite or task.get("task_id", task.get("task")) != i
                    or task.get("trials") != trials or task.get("seed") != 42
                    or [ep["episode"] for ep in episodes] != list(range(trials))
                    or sum(int(ep["success"]) for ep in episodes) != task["successes"]):
                return f"invalid episode data in {suite}/{path.name}"
            wins += task["successes"]
            if official:
                continue
            for ep in episodes:
                trace = ep.get("trace", [])
                if (len(ep.get("initial_state_sha256", "")) != 64 or "jerk_2nd_mse" not in ep
                        or not trace or [r["physical_step"] for r in trace] != list(range(0, ep["steps"], stride))
                        or any(len(r["action_depths"]) != steps or r["video_depth"] not in (12, 30)
                               or "gripper_cmd" not in r or "contact_delta" not in r for r in trace)):
                    return f"incomplete telemetry in {suite}/{path.name}"
                for plan in trace:
                    plans += 1
                    fast += int(plan["video_depth"] == 12)
                    gate_calls += int(plan.get("video_gate_used") is True)
                    if video == "auto" and plan.get("video_gate_used") is False:
                        return f"automatic video gate bypassed in {suite}/{path.name}"
                    if video == "full30" and plan["video_depth"] != 30:
                        return f"unexpected fast video in {suite}/{path.name}"
                    for depth in plan["action_depths"]:
                        if depth not in depths or (plan["video_depth"] == 12 and depth > 12):
                            return f"incompatible action and video depth in {suite}/{path.name}"
                        gear = depths.index(depth)
                        if ((mode.isdigit() and gear != int(mode)) or (tag.startswith("skip_") and gear > 3)
                                or (tag.startswith("loop_") and gear < 3)):
                            return f"action outside allowed gears in {suite}/{path.name}"
                        histogram[gear] += 1
        summary = s["suites"][suite]
        if (summary.get("successes") != wins or summary.get("trials") != trials*10
                or not math.isclose(summary["success_rate"], wins/(trials*10), abs_tol=1e-5)):
            return f"inconsistent summary for {suite}"
        total += wins
    expected = total / (len(suites)*10*trials)
    reported = s["average"] if official else s["overall"]["macro_success_rate"]
    if not math.isclose(reported, expected, abs_tol=0.000051):
        return "inconsistent macro average"
    if not official and routing is not None and mode in ("router", "oracle"):
        routing[tag] = dict(gear_histogram=histogram, single_gear=max(histogram) == sum(histogram),
                            plans=plans, video_gate_calls=gate_calls, fast12_plans=fast,
                            fast12_fraction=round(fast / plans, 6),
                            single_video_depth_in_auto=video == "auto" and fast in (0, plans))
    return None


def log_complete(path, count, router=False, family=None):
    if not path.is_file():
        return False
    with path.open() as stream:
        n = 0
        for n, line in enumerate(stream, 1):
            r = json.loads(line)
            if router:
                if family is not None:
                    fixed = family in ("skip", "loop")
                    if (r.get("family") != family or r.get("label_mode") != ("fixed" if fixed else "target_depth")
                            or (fixed and r.get("epsilon") != SCALES["balanced"])):
                        return False
                if r["epoch"] != n or any(len(r[k]["gear_histogram"]) != 7 or not all(
                        math.isfinite(r[k].get(m, math.nan)) for m in
                        ("reg_loss", "ce_loss", "class_acc", "agreement_acc", "mean_selected_depth", "video_gate_loss"))
                        for k in ("train", "valid")):
                    return False
                for split in ("train", "valid"):
                    stats = r[split]
                    names = ["gear_histogram", "class_gear_histogram", "oracle_gear_histogram"]
                    if split == "valid":
                        names.append("balanced_full30_gear_histogram")
                    if stats.get("samples", 0) <= 0 or any(
                            len(stats.get(k, [])) != 7 or sum(stats[k]) != stats["samples"] for k in names):
                        return False
                    if family == "joint" and not 0 <= stats.get("gate_fast12_fraction_at_0_12", -1) <= 1:
                        return False
            elif (r["update"] != n or r["of"] != count or not all(math.isfinite(r[k]) for k in
                    ("local", "end", "grip", "anchor", "grad_norm", "seconds"))):
                return False
    return n == count


def audit_artifacts(root: Path, run_errors, lat_index, pairs):
    missing = []
    def require(rel):
        path = root / rel
        if not path.is_file() or not path.stat().st_size:
            missing.append(rel)
            return False
        return True

    for name in ("eval_host_manifest", "profile_host_manifest", "horizon_study"):
        require(f"env_and_hardware/{name}.json")
    for pre in ("", "h8_e8_"):
        training = f"training_logs/{pre}"
        routing = f"oracle_and_router_fit/{pre}"
        s1, s2 = training+"stage1_wam_skip.yaml", routing+"stage2_wam_router.yaml"
        if require(s1):
            cfg = yaml.safe_load((root/s1).read_text())
            count = math.ceil(277713 / cfg["global_batch"]) * cfg["epochs"]
            log = training+"stage1_skip7_metrics.jsonl"
            if not log_complete(root/log, count):
                missing.append(log)
        if require(s2):
            cfg = yaml.safe_load((root/s2).read_text())
            for family in ("joint", *FAMILIES):
                log = routing+family+"_train.jsonl"
                if not log_complete(root/log, cfg["epochs"], router=True, family=family):
                    missing.append(log)
        require(routing+"labels_manifest.json")
    for tag, group in required_runs().items():
        if tag in run_errors:
            missing.append(f"{group}/{tag}")
    require("latency_3090/latency_breakdown.jsonl")
    missing_timings = sorted(required_timings() - {tag for tag, n in lat_index if tag.endswith(f"_n{n}")})
    if lat_index and missing_timings:
        missing.append("latency_3090/incomplete_measurements")
    plots = "paired_stats_and_plots/"
    for file in ("master_table.csv", "paired_comparisons.json", "pareto_frontier.png", "horizon_comparison.json"):
        require(plots+file)
    if not pairs or any("status" in pair for pair in pairs):
        missing.append(plots+"incomplete_pairs")
    if not any((root/plots).glob("waveform_*.png")):
        missing.append(plots+"waveform_*.png")
    return dict(missing_checklist=missing, missing_timing_tags=missing_timings,
                required_runs=len(required_runs()), run_problems=run_errors)
