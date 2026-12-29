"""Fresh F service with its own graph, inherited GPU lock and a single simulator child."""
import ctypes
import os
from pathlib import Path
import sys
import json
import signal

if __name__ == "__main__":
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() == 1:
        raise SystemExit("missing B supervisor")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from eval19 import Evaluation, require
    from adapter import worker
    job = json.loads(sys.argv[1])
    require(int(os.environ["R19B_GPU_LOCK_FD"]) >= 3 and os.fstat(int(os.environ["R19B_GPU_LOCK_FD"])),
            "no inherited device lease")
    worker(Evaluation(os.environ["BENCH"], job["model"]), job)
