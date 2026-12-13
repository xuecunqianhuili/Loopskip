"""Standalone depth heatmap: rows = physical replans, columns = flow steps."""
import argparse
import json
from pathlib import Path
import numpy as np


def plot(path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    record = json.loads(Path(path).read_text())
    trace = record["trace"]
    physical = sorted({r["physical_step"] for r in trace})
    flow = sorted({r["flow_step"] for r in trace})
    matrix = np.full((len(physical), len(flow)), np.nan)
    index = {s: i for i, s in enumerate(physical)}
    for r in trace:
        matrix[index[r["physical_step"]], r["flow_step"]] = r["depth"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    im = axes[0].imshow(matrix.T, origin="lower", aspect="auto", vmin=2, vmax=42)
    ticks = np.linspace(0, len(physical) - 1, min(8, len(physical)), dtype=int)
    axes[0].set_xticks(ticks, [physical[i] for i in ticks])
    axes[0].set_yticks(flow)
    axes[0].set(xlabel="Physical environment step", ylabel="Flow integration step", title=f"{record['task']} / {record['policy']}")
    fig.colorbar(im, ax=axes[0], label="Selected DiT blocks")
    depths = np.nanmean(matrix, axis=1).tolist()
    end = record.get("env_steps", physical[-1])
    axes[1].step(physical + [end], depths + [depths[-1]], where="post")
    axes[1].set(xlabel="Physical environment step", ylabel="Mean depth per flow step", ylim=(0, 45))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("record")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    plot(args.record, args.output)

