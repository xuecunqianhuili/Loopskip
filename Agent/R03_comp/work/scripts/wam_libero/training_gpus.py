"""Admission check for the explicitly assigned local GPU pool. Never modify device or peer state."""
import csv
import json
import os
import subprocess
import sys
import time


def choose(pool, count, info, busy, exclusive):
    candidates = [i for i in pool if info[i][1] >= 32000]
    candidates.sort(key=lambda i: (info[i][0] in busy, -info[i][1]))
    if exclusive:
        candidates = [i for i in candidates if info[i][0] not in busy]
    keep = set(candidates[:count])
    return [i for i in pool if i in keep] if len(keep) == count else []


def query(kind, fields):
    cmd = ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"]
    return csv.reader(subprocess.check_output(cmd, text=True).splitlines(), skipinitialspace=True)


if __name__ == "__main__":
    pool = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    count = int(os.getenv("GPUS", "4"))
    exclusive = os.getenv("WAM_REQUIRE_EXCLUSIVE") == "1"
    if len(set(pool)) != len(pool) or not 0 < count <= len(pool):
        raise SystemExit("Invalid training GPU pool or count")
    while True:
        info = {i: (device, int(free)) for i, device, free in query("gpu", "index,uuid,memory.free")}
        busy = {device for device, in query("compute-apps", "gpu_uuid")}
        selected = choose(pool, count, info, busy, exclusive)
        print(json.dumps(dict(training_gpus=selected, require_exclusive=exclusive,
                              shared=[i for i in pool if info[i][0] in busy],
                              free_mib={i: info[i][1] for i in pool})), file=sys.stderr, flush=True)
        if selected:
            print(",".join(selected))
            break
        time.sleep(60)
