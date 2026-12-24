"""Read both Stage 1 logs without importing torch or changing any training files."""
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/wam_runs/inspection"
DEPTHS = (4, 6, 9, 12, 18, 24, 30)
STEPS = (2, 5, 10)
NAMES = {f"g{g}_n{n}" for g in range(7) for n in STEPS}
LOSSES = ("local", "end", "grip", "anchor")


def window(rows):
    metrics = {key: fmean(r[key] for r in rows) for key in (*LOSSES, "grad_norm", "seconds")}
    metrics["loss"] = sum(metrics[key] * w for key, w in zip(LOSSES, (1, .5, .1, .5)))
    metrics["grad_max"] = max(r["grad_norm"] for r in rows)
    metrics["above_clip"] = sum(r["grad_norm"] > 1 for r in rows)
    return dict(first=rows[0]["update"], last=rows[-1]["update"], **metrics)


def timing_rows(rows, limit=630):
    """Compare complete 7 x 3 cycles within the current execution mode."""
    end = len(rows) // 21 * 21
    if not end:
        return []
    fields = ("dense_first_frame", "compile_teacher", "emulate_precision_casts", "compact_kv", "prefetch",
              "teacher_graph")
    mode = tuple(rows[-1].get(k) for k in fields)
    start = end
    while start >= 21 and end - start < limit:
        block = rows[start - 21:start]
        if any(tuple(r.get(k) for k in fields) != mode for r in block):
            break
        start -= 21
    # The first compiled step can include cold-start costs.
    if mode[1] and start < end - 21 and (start == 0 or tuple(rows[start - 1].get(k) for k in fields) != mode):
        start += 21
    return rows[start:end]


def inspect(rows, batch):
    last = rows[-1]
    anomalies = []
    for i, row in enumerate(rows, 1):
        if (row["update"] != i or row["of"] != last["of"] or row["schedule"] not in NAMES
                or row["schedule"] != f"g{row['gear']}_n{row['steps']}"
                or not all(math.isfinite(row[k]) for k in (*LOSSES, "grad_norm", "lr_action", "seconds"))):
            anomalies.append(i)
    end = len(rows) // 21 * 21
    bad_blocks = [i + 1 for i in range(0, end, 21) if {r["schedule"] for r in rows[i:i+21]} != NAMES]
    summary = dict(latest=last, invalid_lines=anomalies, bad_block_starts=bad_blocks,
                   blocks=end // 21, counts=dict(sorted(Counter(r["schedule"] for r in rows).items())))
    if not end or anomalies or bad_blocks:
        return summary
    recent = timing_rows(rows)
    if not recent:
        return summary
    speed = fmean(r["seconds"] for r in recent)
    times = [[fmean(r["seconds"] for r in recent if r["gear"] == g and r["steps"] == n)
              for n in STEPS] for g in range(7)]
    return dict(**summary, first_window=window(rows[:min(end, 210)]),
                last_window=window(rows[max(0, end - 210):end]),
                timing_updates=len(recent), timing_first=recent[0]["update"], timing_last=recent[-1]["update"],
                seconds_by_gear_steps=times, mean_seconds=speed,
                windows_per_second=batch / speed, eta_hours=(last["of"] - last["update"]) * speed / 3600)


def plot(rows, stats, horizon, timestamp, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    blocks = [window(rows[i:i+21]) for i in range(0, stats["blocks"] * 21, 21)]
    x = [b["last"] for b in blocks]
    last = rows[-1]
    plt.rcParams.update({"font.family": ["DejaVu Sans", "WenQuanYi Micro Hei"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#a5b5bd",
                         "axes.titleweight": "bold", "text.color": "#182d42", "axes.labelcolor": "#40576d"})
    fig = plt.figure(figsize=(12, 6.3), facecolor="white")
    grid = fig.add_gridspec(2, 2, width_ratios=(2.05, 1), height_ratios=(1.8, 1),
                            left=.075, right=.97, top=.78, bottom=.14, wspace=.28, hspace=.55)
    ax, grad, heat = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[:, 1])
    fig.text(.055, .928, f"LoopSkip   /   LIBERO      {horizon}      Stage 1", size=18, weight="bold")
    fig.text(.055, .872, f"第 {last['epoch']} 轮     ·     {last['update']:,} / {last['of']:,} 更新"
             f"     ·     {last['update']/last['of']:.1%}     ·     {timestamp} UTC", color="#40576d", size=11)
    for key, color in zip(LOSSES, ("#036c83", "#cc5737", "#7852ad", "#578339")):
        ax.plot(x, [b[key] for b in blocks], lw=1.65, color=color, label=key)
    for a, b in zip(rows, rows[1:]):
        if any(a.get(k, False) != b.get(k, False)
               for k in ("compile_teacher", "emulate_precision_casts", "teacher_graph")):
            for axis in (ax, grad):
                axis.axvline(a["update"], color="#526a7b", lw=1, ls=":")
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    ax.set_yticks([v for v in (.005, .01, .02, .05, .1, .2, .5, 1, 2) if low < v < high])
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title("四项损失  ·  对数刻度", loc="left", pad=12)
    ax.legend(ncol=4, frameon=False, loc="upper right", columnspacing=1.2)
    grad.plot(x, [b["grad_norm"] for b in blocks], lw=1.6, color="#036c83")
    grad.axhline(1, color="#cc5737", lw=1, ls="--")
    grad.set_title("裁剪前梯度范数  ·  虚线为裁剪阈值 1.0", loc="left", pad=9)
    grad.set_ylim(bottom=0)
    for a in (ax, grad):
        a.grid(axis="y", color="#dfe7ec", which="both", alpha=.65)
        a.set_xlim(0, x[-1])
    times = stats["seconds_by_gear_steps"]
    im = heat.imshow(times, cmap="GnBu", aspect="auto")
    heat.set_title("平均每步耗时（秒）", loc="left", pad=12)
    heat.set_xticks(range(3), [f"N = {n}" for n in STEPS])
    heat.set_yticks(range(7), [f"G{g}   {d:2} 层" for g, d in enumerate(DEPTHS)])
    heat.tick_params(length=0, pad=7)
    for g, row in enumerate(times):
        for j, t in enumerate(row):
            heat.text(j, g, f"{t:.2f}", ha="center", va="center", size=12,
                      color="white" if im.norm(t) > .62 else "#16384d")
    fig.text(.075, .045, f"横轴为更新次数，每 21 步取均值。曲线截至第 {x[-1]:,} 步。", color="#526a7b")
    fig.text(.68, .045, f"耗时取最近 {stats['timing_updates'] // 21} 个完整分组，共 {stats['timing_updates']} 步。", color="#526a7b")
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for prefix, horizon in (("h8_e8_", "8/8"), ("", "32/10")):
        cfg = yaml.safe_load((ROOT / f"results/libero/training_logs/{prefix}stage1_wam_skip.yaml").read_text())
        path = ROOT / cfg["output"] / "metrics.jsonl"
        if not path.is_file():
            report[horizon] = {"status": "pending"}
            continue
        with path.open() as stream:
            rows = [json.loads(line) for line in stream if line.endswith("\n")]
        if not rows:
            report[horizon] = {"status": "no complete updates"}
            continue
        timestamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime("%F %T")
        stats = inspect(rows, cfg["global_batch"])
        report[horizon] = dict(metrics_utc=timestamp, **stats)
        if "last_window" in stats:
            plot(rows, stats, horizon, timestamp, OUT / f"{prefix}loss.png")
    result = json.dumps(report, indent=2)
    (OUT / "training.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
