"""Download official low-dimensional PH data and infer a valid state config."""
import argparse
import copy
import json
from pathlib import Path
import h5py
import numpy as np
import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="simulator/datasets/robomimic_hdf5")
    p.add_argument("--download", action="store_true")
    p.add_argument("--tasks", nargs="+", default=["lift", "can", "square", "tool_hang"])
    p.add_argument("--output", default="configs/robomimic_state.local.yaml")
    p.add_argument("--version", choices=["v1.5", "v1.4.1"], default="v1.5")
    p.add_argument("--image", action="store_true")
    args = p.parse_args()
    root = Path(args.root).resolve()
    suffix = "v15" if args.version == "v1.5" else "v141"
    kind = "image" if args.image else "low_dim"
    filename = f"{kind}_{suffix}.hdf5"
    if args.download:
        if args.image:
            p.error("Render image HDF5 from raw data with robomimic dataset_states_to_obs.py; image download is unavailable")
        from huggingface_hub import hf_hub_download
        for task in args.tasks:
            downloaded = Path(hf_hub_download("robomimic/robomimic_datasets", f"{args.version}/{task}/ph/{filename}", repo_type="dataset", local_dir=root / "download"))
            target = root / task / "ph" / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(downloaded)
    keys = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"] + ([] if args.image else ["object"])
    spec = {"backend": "robomimic", "split_seed": 42, "val_fraction": .1, "proprio_keys": keys,
            "image_keys": ["agentview_image", "robot0_eye_in_hand_image"] if args.image else [], "image_size": 84, "tasks": []}
    pd, ad = 0, 0
    audit = []
    for task in args.tasks:
        path = root / task / "ph" / filename
        with h5py.File(path, "r") as f:
            demos = list(f["data"])
            first = f["data"][demos[0]]
            dims = sum(int(np.prod(first["obs"][k].shape[1:])) for k in keys)
            pd, ad = max(pd, dims), max(ad, first["actions"].shape[-1])
            audit.append({"task": task, "episodes": len(demos), "proprio_dim": dims, "env_args": json.loads(f["data"].attrs["env_args"])})
            spec["tasks"].append({"name": task, "path": str(path), "group": "easy" if task in ("lift", "can") else "hard", "action_dim": first["actions"].shape[-1], "horizon": 700 if task == "tool_hang" else 400})
    dest = Path(args.output).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    manifest = dest.with_name(dest.stem + ".tasks.yaml")
    manifest.write_text(yaml.safe_dump(spec, sort_keys=False))
    cfg = yaml.safe_load(Path("configs/stage1_elastic_robomimic.yaml").read_text())
    cfg["model"].update(proprio_dim=pd, action_dim=ad, num_tasks=len(args.tasks), num_views=len(spec["image_keys"]))
    cfg["data"]["manifest"] = str(manifest)
    dest.write_text(yaml.safe_dump(cfg, sort_keys=False))
    dest.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps({"config": str(dest), "proprio_dim": pd, "action_dim": ad, "tasks": len(args.tasks)}))


if __name__ == "__main__":
    main()

