"""Avoid LIBERO's interactive import and keep its config inside this project."""
import argparse
from pathlib import Path
import yaml

p = argparse.ArgumentParser()
p.add_argument("--output", default="simulator/libero_config")
args = p.parse_args()
root = Path(__file__).resolve().parents[1]
base = root / "simulator/LIBERO/libero/libero"
config = {"benchmark_root": str(base), "bddl_files": str(base / "bddl_files"), "init_states": str(base / "init_files"),
          "assets": str(base / "assets"), "datasets": str(root / "simulator/datasets/libero_hdf5")}
out = Path(args.output).resolve()
out.mkdir(parents=True, exist_ok=True)
(out / "config.yaml").write_text(yaml.safe_dump(config))
print(f"export LIBERO_CONFIG_PATH={out}")

