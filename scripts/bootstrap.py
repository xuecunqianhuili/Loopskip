"""Clone references without installing their conflicting training environments."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPOS = {
    "third_git/Looped-DiT": "OpenSenseNova/Looped-DiT",
    "third_git/MoDE_Diffusion_Policy": "intuitive-robots/MoDE_Diffusion_Policy",
    "third_git/flower_vla_calvin": "intuitive-robots/flower_vla_calvin",
    "third_git/TaH": "thu-nics/TaH",
    "third_git/MoLe-VLA-Pytorch": "RoyZry98/MoLe-VLA-Pytorch",
    "third_git/dreamzero": "dreamzero0/dreamzero",
    "simulator/robomimic": "ARISE-Initiative/robomimic",
    "simulator/robosuite": "ARISE-Initiative/robosuite",
    "simulator/LIBERO": "Lifelong-Robot-Learning/LIBERO",
    "simulator/ManiSkill": "haosulab/ManiSkill",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["all", "references", "simulators"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    lock_path = ROOT / "sources.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    failed = []
    for folder, repo in REPOS.items():
        if args.group == "references" and folder.startswith("simulator/"):
            continue
        if args.group == "simulators" and folder.startswith("third_git/"):
            continue
        dest = ROOT / folder
        url = f"https://github.com/{repo}.git"
        print(folder, url, flush=True)
        if args.dry_run:
            continue
        try:
            if not dest.exists():
                revision = lock.get(folder, {}).get("commit")
                subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True, timeout=180)
                if revision:
                    subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", revision], check=True)
                    subprocess.run(["git", "-C", str(dest), "checkout", "--detach", revision], check=True)
            sha = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
            lock[folder] = {"url": url, "commit": sha}
        except (subprocess.SubprocessError, OSError) as exc:
            failed.append(folder)
            print(f"FAILED {folder}: {exc}", flush=True)
    if not args.dry_run:
        lock_path.write_text(json.dumps(lock, indent=2) + "\n")
        for name in ("robomimic_hdf5", "libero_hdf5"):
            (ROOT / "simulator/datasets" / name).mkdir(parents=True, exist_ok=True)
    if failed:
        raise SystemExit(f"Incomplete clones: {failed}; successful clones have been retained.")


if __name__ == "__main__":
    main()

