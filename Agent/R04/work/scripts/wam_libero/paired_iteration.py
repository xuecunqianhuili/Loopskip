"""Compare a fixed LIBERO iteration subset with an existing baseline using only task JSONs."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from statistics import fmean, median

DEFAULT_BASELINE = Path(__file__).resolve().parents[2] / "results/libero/baselines/loopedwam_e_ka4_n2"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
DEPTHS = (4, 6, 9, 12, 18, 24, 30)
HASH = re.compile(r"[0-9a-fA-F]{64}")
RESAMPLES = 5000


def read_task(root, suite, task, signatures):
    paths = [p for p in (root / suite).glob("task*.json") if re.fullmatch(rf"task0*{task}\.json", p.name)]
    if not paths:
        return {}, {}
    if len(paths) != 1:
        raise ValueError(f"{suite} 的任务 {task} 有多个记录文件，无法确定版本")
    path, = paths
    row = json.loads(path.read_text(encoding="utf-8"))
    cfg = row.get("run_config", {})
    seed = row["seed"]
    if (row["suite"] != suite or row.get("task_id", row.get("task")) != task
            or type(seed) is not int or cfg.get("seed", seed) != seed):
        raise ValueError(f"{path} 的任务或种子不一致")
    # Do not pool runs from different checkpoints, routing settings or execution horizons.
    sig = (seed, row.get("action_horizon"), row.get("executed_actions"),
           json.dumps({k: v for k, v in cfg.items() if k != "trials"}, sort_keys=True))
    if signatures.setdefault(root, sig) != sig:
        raise ValueError(f"{path} 与同一目录其他任务的配置不一致")
    episodes = {}
    for ep in row["episodes"]:
        idx = ep["episode"]
        if (type(idx) is not int or not 0 <= idx < 50 or idx in episodes
                or type(ep["success"]) is not bool or ep.get("seed", seed) != seed
                or type(ep["steps"]) is not int or not 1 <= ep["steps"] <= step_limit(suite, cfg)
                or ep.get("failure_reason")):
            raise ValueError(f"{path} 的第 {idx} 局数据无效或重复")
        episodes[idx] = ep
    if (row["trials"] != len(episodes) or row["successes"] != sum(ep["success"] for ep in episodes.values())):
        raise ValueError(f"{path} 的汇总与逐局记录不一致")
    return row, episodes


def step_limit(suite, cfg):
    return cfg.get("max_steps") or (700 if suite == "libero_10" else 400)


def validate_trace(row, ep):
    prefix = row["executed_actions"]
    if (row["action_horizon"], prefix) not in ((8, 8), (32, 10)):
        raise ValueError("预测长度与执行前缀无效")
    trace = ep["trace"]
    if [chunk["physical_step"] for chunk in trace] != list(range(0, ep["steps"], prefix)):
        raise ValueError("重规划轨迹缺失或步号错误")
    for chunk in trace:
        depths, ms = chunk["action_depths"], chunk["total_ms"]
        if (not depths or len(depths) != row.get("run_config", {}).get("steps", len(depths))
                or any(d not in DEPTHS for d in depths)
                or ("action_gears" in chunk and chunk["action_gears"] != [DEPTHS.index(d) for d in depths])
                or type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0):
            raise ValueError("动作深度、挡位或推理时间无效")


def wilson(wins, n):
    if not n:
        return None
    z, p = 1.96, wins / n
    mid = p + z * z / (2 * n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((mid + sign * radius) / (1 + z * z / n), 6) for sign in (-1, 1)]


def paired_ci(deltas):
    """Resample matched episode differences, keeping the two outcomes together."""
    rng = random.Random(42)
    n = len(deltas)
    draws = sorted(sum(rng.choices(deltas, k=n)) * 100 / n for _ in range(RESAMPLES))
    return [round(draws[int(q * (RESAMPLES - 1))], 3) for q in (0.025, 0.975)]


def summarize(records):
    pairs = [(a, b) for a, b, reason in records if reason is None]
    n = len(pairs)
    wins = sum(a["success"] for a, _ in pairs)
    ref = sum(b["success"] for _, b in pairs)
    deltas = [int(a["success"]) - int(b["success"]) for a, b in pairs]
    chunks = [chunk for a, _ in pairs for chunk in a["trace"]]
    depths = [depth for chunk in chunks for depth in chunk["action_depths"]]
    times = sorted(chunk["total_ms"] for chunk in chunks)
    return dict(
        planned=len(records), observed=sum(a is not None for a, _, _ in records),
        paired_episodes=n, excluded=len(records) - n, successes=wins, baseline_successes=ref,
        success_rate=wins / n if n else None, baseline_success_rate=ref / n if n else None,
        wilson_ci95=wilson(wins, n), baseline_wilson_ci95=wilson(ref, n),
        diff_pp=round(100 * (wins - ref) / n, 3) if n else None,
        bootstrap_ci95_pp=paired_ci(deltas) if n else None,
        run_only_wins=deltas.count(1), baseline_only_wins=deltas.count(-1),
        chunks=len(chunks), mean_action_depth=round(fmean(depths), 3) if depths else None,
        mean_chunk_ms=round(fmean(times), 3) if times else None,
        p50_chunk_ms=round(median(times), 3) if times else None,
        p95_chunk_ms=round(times[math.ceil(.95 * len(times)) - 1], 3) if times else None,
    )


def compare(run, baseline, tasks, trials):
    """Project each side onto the requested episode keys before checking hashes."""
    signatures, missing, timings = {}, [], Counter()
    by_suite = {suite: [] for suite in SUITES}
    for suite, records in by_suite.items():
        for task in tasks:
            row, left = read_task(run, suite, task, signatures)
            base, right = read_task(baseline, suite, task, signatures)
            for idx in range(trials):
                a, b = left.get(idx), right.get(idx)
                reason = None
                if a is None:
                    reason = "缺少实验记录"
                elif b is None:
                    reason = "缺少对照记录"
                elif row["seed"] != base["seed"]:
                    reason = "种子不一致"
                elif step_limit(suite, row.get("run_config", {})) != step_limit(suite, base.get("run_config", {})):
                    reason = "物理步数上限不一致"
                else:
                    hashes = [ep.get("initial_state_sha256") for ep in (a, b)]
                    if not all(isinstance(h, str) and HASH.fullmatch(h) for h in hashes):
                        reason = "初态哈希无效或缺失"
                    elif hashes[0].lower() != hashes[1].lower():
                        reason = "初态哈希不一致"
                    else:
                        validate_trace(row, a)
                        timings[row.get("evaluator", {}).get("timing", "unknown")] += len(a["trace"])
                if reason:
                    missing.append(dict(suite=suite, task_id=task, episode=idx, reason=reason))
                records.append((a, b, reason))

    return dict(status="partial" if missing else "complete", run=str(run), baseline=str(baseline),
                tasks=tasks, trials=trials, bootstrap_resamples=RESAMPLES, bootstrap_seed=42,
                timing_chunks=dict(timings), timing_scope="闭环观测耗时，非 RTX 3090 独立计时",
                suites={k: summarize(v) for k, v in by_suite.items()},
                overall=summarize([r for records in by_suite.values() for r in records]),
                exclusions=missing)


def markdown(report):
    def value(x):
        return "—" if x is None else f"{x:.2f}"

    def rate(x):
        return "—" if x is None else f"{100*x:.2f}%"

    total = report["overall"]
    status = "部分完成" if report["exclusions"] else "已完成所选子集"
    lines = [
        "# LIBERO 快速迭代配对报告", "",
        f"**{status}**。仅用于迭代筛查，不作正式验收结论。", "",
        f"实验目录 `{report['run']}`  ", f"对照目录 `{report['baseline']}`", "",
        f"四个套件各选任务 {', '.join(map(str, report['tasks']))}，各取前 {report['trials']} 个官方初态。"
        f"共计划 {total['planned']} 局，已读 {total['observed']} 局，有效配对 {total['paired_episodes']} 局。",
        "",
        "| 套件 | 配对 / 计划 | 实验成功率 | 对照成功率 | 差值（百分点） | 差值 95% 区间 | 平均动作层数 | 平均推理 ms | P50 / P95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in [*report["suites"].items(), ("合计", total)]:
        ci = s["bootstrap_ci95_pp"]
        interval = "—" if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]"
        lines.append(f"| {name} | {s['paired_episodes']} / {s['planned']} | {rate(s['success_rate'])} | "
                     f"{rate(s['baseline_success_rate'])} | {value(s['diff_pp'])} | {interval} | "
                     f"{value(s['mean_action_depth'])} | {value(s['mean_chunk_ms'])} | "
                     f"{value(s['p50_chunk_ms'])} / {value(s['p95_chunk_ms'])} |")
    lines += ["", f"实验独胜 {total['run_only_wins']} 局，对照独胜 {total['baseline_only_wins']} 局。"
              "成功率与差值仅按有效配对逐局汇总。差值为实验减对照。"
              "按配对局重采样 5,000 次，种子 42。样本量小或无胜负差时区间可能退化，不能据此认定等效。", "",
              f"共 {total['chunks']} 次重规划，动作深度按去噪步平均。时间来自实验轨迹每个动作块的 total_ms。"
              "包含冷启动与共享设备等待，合批记录使用整批耗时。非 RTX 3090 独立计时。", ""]
    if report["exclusions"]:
        reasons = Counter(r["reason"] for r in report["exclusions"])
        lines += ["## 未计入配对的记录", "", *(f"- {k} {v} 局" for k, v in reasons.items()), "",
                  "逐局原因见同目录 paired_iteration.json。仅统计落盘的任务 JSON，运行中的 SQLite 暂不计入。", ""]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--partial", action="store_true", help="Include only validated pairs from completed task JSONs")
    args = p.parse_args(argv)
    if len(set(args.tasks)) != len(args.tasks) or not set(args.tasks) <= set(range(10)) or not 1 <= args.trials <= 50:
        p.error("任务编号必须在 0–9 之间且不重复，每任务局数应为 1–50")
    if not args.baseline.is_dir() or not args.run.is_dir():
        p.error("实验和对照目录必须存在")
    try:
        report = compare(args.run, args.baseline, args.tasks, args.trials)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        p.error(f"数据校验失败，{exc}")
    if report["exclusions"] and not args.partial:
        p.error(f"有 {len(report['exclusions'])} 局未配对，首个原因为{report['exclusions'][0]['reason']}。"
                "如需查看已配对部分，请加 --partial")
    args.out.mkdir(parents=True, exist_ok=True)
    for suffix, body in [("json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
                         ("md", markdown(report))]:
        path = args.out / f"paired_iteration.{suffix}"
        tmp = path.with_suffix(f".{suffix}.tmp")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(path)
        print(path)


if __name__ == "__main__":
    main()
