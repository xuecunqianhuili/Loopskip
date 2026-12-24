"""Extract engineering measurements only. Never count wins in the engineering set."""

from report13 import *
import numpy as np
import sys


def summarize(b, sig):
    root = runroot(b, sig, "cold")
    gate(b, sig)
    data = dict(
        bench=b, sig=sig, scored=False, cold_count=16, queries=0, controls=0, latency={}, step0=[], paths={}
    )
    wall = []
    for cell in sample(b):
        snapshot = load(root / "step0" / f"{cell}.json")
        proof = snapshot["proof"]
        key = snapshot["trial"]
        data["step0"].append(
            dict(
                task=key["task"],
                scene_seed=key["scene_seed"],
                condition=key["condition"],
                command_hashes={
                    r: {k: v["sha256"] for k, v in proof["paths"][r]["io"]["command"].items()} for r in ROUTES
                },
                noise=proof["paths"]["C"]["evidence"]["noise"],
                device=key["device"],
                uuid=key["device"]["uuid"],
                initial_id=key["initial_id"],
            )
        )
    for r in ROUTES:
        lat = np.concatenate(
            [load(root / "step0" / f"{cell}.json")["latency"][r]["samples_ms"] for cell in sample(b)]
        )
        data["latency"][r] = dict(
            mean_ms=float(np.mean(lat)),
            p50_ms=float(np.median(lat)),
            p95_ms=float(np.percentile(lat, 95)),
            n=len(lat),
        )
        episodes = [load(rowfile(root, r, c, 0, i)) for c in sample(b) for i in [1, 2]]
        data["paths"][r] = dict(
            peak_reserved_MiB=max(ep["peak_reserved_mib"] for ep in episodes),
            plans=[ep["queries"] for ep in episodes],
            controls=[ep["steps"] for ep in episodes],
        )
        data["queries"] += sum(ep["queries"] for ep in episodes)
        data["controls"] += sum(ep["steps"] for ep in episodes)
        wall.extend(ep["episode_s"] for ep in episodes)
    data["cumulative_control_wall_s"] = sum(wall)
    data["GPU_traces"] = [str(p.relative_to(OUT)) for p in sorted((OUT / "logs" / b / sig).glob("*.gpu.jsonl"))]
    seal(root / "engineering.json", data)
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    summarize(*sys.argv[1:])
