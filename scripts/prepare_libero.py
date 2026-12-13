"""Build Spatial+Long manifest using official suite order and cached language."""
import argparse
import json
from pathlib import Path
import numpy as np
import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--embeddings", required=True, help="NPZ mapping official task name to a frozen language vector")
    p.add_argument("--output", default="configs/libero_tasks.local.yaml")
    args = p.parse_args()
    from libero.libero import benchmark
    embeddings = np.load(args.embeddings)
    spec = {"backend": "libero", "split_seed": 42, "val_fraction": .1, "proprio_keys": ["ee_pos", "ee_ori", "gripper_states"],
            "image_keys": ["agentview_rgb", "eye_in_hand_rgb"], "image_size": 128, "rollout_flip_vertical": False, "tasks": []}
    dims = set()
    for name in ("libero_spatial", "libero_10"):
        suite = benchmark.get_benchmark_dict()[name]()
        for i in range(suite.n_tasks):
            task = suite.get_task(i)
            path = Path(args.root).resolve() / suite.get_task_demonstration(i)
            if not path.exists():
                raise FileNotFoundError(path)
            vector = embeddings[task.name].astype(np.float32).reshape(-1)
            dims.add(len(vector))
            spec["tasks"].append({"name": task.name, "suite": name, "task_index": i, "path": str(path),
                                  "group": "easy" if name == "libero_spatial" else "hard", "horizon": 220 if name == "libero_spatial" else 520,
                                  "language_text": task.language, "language": vector.tolist()})
    if len(dims) != 1:
        raise ValueError("All language embeddings must have the same dimension")
    Path(args.output).write_text(yaml.safe_dump(spec, sort_keys=False))
    print(json.dumps({"manifest": args.output, "language_dim": dims.pop(), "num_tasks": len(spec["tasks"])}))


if __name__ == "__main__":
    main()

