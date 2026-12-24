"""R08 runner. Source env.sh and invoke with $TRAIN. Worker subprocesses use $EASY."""
from pathlib import Path
import os
import subprocess
import sys

from common import C, OUT, read, digest
from devices import env_for


def gate1(path):
    path = Path(path).resolve(strict=True)
    assert path.parent == C / "tmp_ckpt_test"
    if not (C / "bench_images.json").exists():
        subprocess.run([os.environ["TRAIN"],"src/bench_inputs.py"], check=True)
    subprocess.run([os.environ["EASY"], "src/inference.py", "gate1", str(path)], env=env_for([0]), check=True)
    report = read(path.parent / "forward.json")
    assert report["status"] == "PASS" and report["sha256"] == digest(path)
    print(report)


if __name__ == "__main__":
    assert os.getenv("TMUX") and Path.cwd() == OUT
    mode, *args = sys.argv[1:]
    if mode == "gate1":
        gate1(*args)
    elif mode == "matrix":
        from matrix08 import matrix
        matrix()
    else:
        raise SystemExit("expected gate1 or matrix")
