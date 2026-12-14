import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from loopskip.models.elastic_dit import DEPTHS

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot


def render(path, number):
    with path.open() as source:
        episode = next(row for row in map(json.loads, source) if row["episode"] == number)
    trace = episode["trace"]
    starts = [chunk["frame"] for chunk in trace]
    lengths = np.diff(starts + [len(episode["actions"])])
    depths = np.array(DEPTHS)[[chunk["gears"] for chunk in trace]]
    grid = np.repeat(depths, lengths, axis=0)
    figure, (curve, heat) = pyplot.subplots(2, 1, figsize=(10, 4), sharex=True, layout="constrained")
    curve.stairs(grid.mean(1), np.arange(len(grid) + 1) - 0.5, baseline=None, color="#146c68")
    curve.set(ylabel="Mean depth", ylim=(0, 45), title=f"{path.parent.name}   /   {path.parent.parent.name}")
    grip = curve.twinx()
    grip.plot(np.array(episode["actions"])[:, -1], color="#c36d3b", alpha=0.7)
    grip.set(ylabel="Gripper command", ylim=(-1.1, 1.1))
    image = heat.imshow(grid.T, cmap="viridis", aspect="auto", vmin=min(DEPTHS), vmax=max(DEPTHS), interpolation="nearest")
    heat.set(xlabel="Executed frame", ylabel="Flow time", yticks=range(grid.shape[1]),
             yticklabels=[f"{1 - index / grid.shape[1]:g}" for index in range(grid.shape[1])])
    figure.colorbar(image, ax=[curve, heat], label="DiT blocks")
    figure.savefig(path.parent / f"episode_{number:03d}.png", dpi=150)
    pyplot.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    arguments = parser.parse_args()
    for source in arguments.root.rglob("episodes.jsonl"):
        render(source, arguments.episode)
