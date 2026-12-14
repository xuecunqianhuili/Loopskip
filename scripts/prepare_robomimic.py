import argparse
import os
import subprocess
import sys
from pathlib import Path

import h5py
from huggingface_hub import hf_hub_download


def prepare(task, args):
    relative = f"{task}/ph/low_dim_v15.hdf5"
    source = args.root / relative
    if not source.exists():
        cached = hf_hub_download(repo_id="robomimic/robomimic_datasets", repo_type="dataset",
                                 filename="v1.5/" + relative)
        source.parent.mkdir(parents=True, exist_ok=True)
        if source.is_symlink():
            source.unlink()
        source.symlink_to(cached)
    if not args.rgb:
        return
    target = (args.rgb_root or args.root) / task / "ph/image_v15.hdf5"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print(f"Keeping {target}")
        return
    partial = target.with_suffix(".part")
    camera, size = ("sideview", 240) if task == "tool_hang" else ("agentview", 84)
    command = [sys.executable, "-m", "robomimic.scripts.dataset_states_to_obs", "--dataset", str(source),
               "--output_name", str(partial.absolute()), "--done_mode", "2", "--camera_names", camera,
               "robot0_eye_in_hand", "--camera_height", str(size), "--camera_width", str(size),
               "--exclude-next-obs", "--compress"]
    if args.sample:
        command.extend(["--n", "3"])
    environment = os.environ.copy()
    environment.setdefault("MUJOCO_GL", "egl")
    environment["PYTHONPATH"] = os.pathsep.join([str(Path("simulator/robomimic").absolute()),
                                                str(Path("simulator/conversion_packages").absolute()),
                                                environment.get("PYTHONPATH", "")])
    subprocess.run(command, check=True, env=environment)
    with h5py.File(partial, "r+") as handle:
        if args.sample and "mask" in handle:
            del handle["mask"]
        if not handle["data"] or f"{camera}_image" not in handle["data/demo_0/obs"]:
            raise ValueError("Missing RGB data")
    partial.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("simulator/datasets/robomimic_hdf5"))
    parser.add_argument("--tasks", nargs="+", default=["lift", "can", "square", "tool_hang"])
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--rgb-root", type=Path)
    parser.add_argument("--sample", action="store_true")
    options = parser.parse_args()
    if options.sample and (not options.rgb or not options.rgb_root or options.root.resolve() == options.rgb_root.resolve()):
        parser.error("Sample conversion requires --rgb and a separate --rgb-root")
    for name in options.tasks:
        prepare(name, options)
