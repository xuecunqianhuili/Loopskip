"""Read-only runtime check in the simulator's own venv. No rendering or CUDA."""

import hashlib, json, os, subprocess, sys
from pathlib import Path
from importlib.metadata import distributions, version

A = Path(os.environ["A"])
twin = os.environ["BENCH"] == "robotwin"
env = "twin" if twin else "gr1"
meta = json.loads((A / f"checks/{env}_runtime.json").read_bytes())


def check(ok, key):
    if not ok:
        raise ValueError(f"simulator dependency mismatch {key}")


def git(where, *cmd):
    return subprocess.check_output(["git", "-C", str(where), *cmd])


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


check(sys.version_info[:2] == (3, 10) and Path(sys.prefix) == A / "env" / env, "python")
if twin:
    folder = A / "vendor/twin/RoboTwin"
    check(git(folder, "rev-parse", "HEAD").decode().strip() == meta["revision"], "RoboTwin commit")
    check(
        hashlib.sha256(git(folder, "diff", "HEAD", "--binary")).hexdigest() == meta["patch"], "FastWAM patch"
    )
    for p, h in meta["sha256"].items():
        check(sha(A / p) == h, p)
    for assets in ("objects", "embodiments", "background_texture"):
        check((folder / "assets" / assets).resolve() == A / "vendor/twin" / meta["assets"] / assets, assets)
    packages = {
        d.metadata["Name"]: d.version
        for d in distributions(path=[str(A / "env/twin/lib/python3.10/site-packages")])
    }
    for key in ("torch", "torchvision", "numpy", "opencv-python", "PyYAML", "Pillow", "pybind11", "h5py"):
        packages[key] = version(key)
    check(packages == meta["dependencies"], "RoboTwin dependency versions")
else:
    for name, rev in meta["commits"].items():
        root = A / "vendor/gr1" / name
        if name == "robosuite":
            tree = A / "review/gr1_robosuite_tree.json"
            check(sha(tree) == meta["robosuite_tree"], "robosuite tree")
            doc = json.loads(tree.read_bytes())
            check(doc["sha"] == rev and not doc["truncated"], "robosuite version")
            for item in doc["tree"]:
                if item["type"] == "blob" and item["path"].startswith("robosuite/"):
                    blob = (root / item["path"]).read_bytes()
                    check(
                        hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() == item["sha"],
                        item["path"],
                    )
        else:
            check(git(root, "rev-parse", "HEAD").decode().strip() == rev, name)
            check(not git(root, "diff", "HEAD", "--", ".", ":!robocasa/models/assets"), name)
    lock = A / "review/gr1_env.lock"
    check(sha(lock) == meta["lock"], "package lock")
    for line in lock.read_text().splitlines():
        name, v = line.split("==")
        check(version(name) == v, name)
print("verified native simulation runtime", env)
