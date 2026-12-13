"""Small deterministic HDF5 fixtures, explicitly not robot benchmark data."""
import argparse
from pathlib import Path
import h5py
import numpy as np
import yaml


def make_data(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    tasks = []
    for task_id in range(2):
        path = root / f"synthetic{task_id}.hdf5"
        with h5py.File(path, "w") as f:
            data = f.create_group("data")
            for d in range(6):
                demo = data.create_group(f"demo_{d}")
                state = rng.normal(size=(12, 4)).astype(np.float32)
                # A learnable conditional mapping with easy/harder nonlinearity.
                action = np.tanh(state[:, :2] * (task_id + 1))
                demo.create_dataset("actions", data=action)
                demo.create_group("obs").create_dataset("state", data=state)
        tasks.append({"name": f"synthetic{task_id}", "path": path.name, "group": "synthetic",
                      "splits": {"train": [f"demo_{i}" for i in range(4)], "val": ["demo_4", "demo_5"]}})
    manifest = root / "tasks.yaml"
    manifest.write_text(yaml.safe_dump({"backend": "synthetic_fixture", "proprio_keys": ["state"], "image_keys": [], "tasks": tasks}))
    config = {"seed": 7, "output": str(root / "elastic"),
              "model": {"action_dim": 2, "proprio_dim": 4, "horizon": 4, "hidden_dim": 32, "heads": 4, "num_tasks": 2, "num_views": 0, "language_dim": 0},
              "data": {"manifest": str(manifest)},
              "train": {"device": "cpu", "mode": "elastic", "gear": 6, "steps": 12, "batch_size": 8, "workers": 0,
                        "lr": .003, "bf16": False, "log_every": 4, "save_every": 12, "val_batches": 2, "cpu_threads": 2}}
    (root / "stage1.yaml").write_text(yaml.safe_dump(config))
    router = {"seed": 7, "output": str(root / "router"), "data": {"train": str(root / "oracle_train"), "val": str(root / "oracle_val")},
              "epsilon_start": .001, "epsilon_end": .001,
              "router": {"hidden_dim": 32, "proprio_dim": 4, "width": 32, "mode": "2d", "allowed_gears": list(range(7))},
              "train": {"device": "cpu", "batch_size": 16, "epochs": 3, "lr": .003}}
    (root / "stage2.yaml").write_text(yaml.safe_dump(router))
    print(manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="outputs/smoke")
    make_data(p.parse_args().output)

