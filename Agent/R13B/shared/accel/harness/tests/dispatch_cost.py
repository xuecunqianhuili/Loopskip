"""Measure Python callback dispatch alone. Excludes all model and simulator operations."""
import json
import os
from pathlib import Path
import statistics
import sys
import time
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from native_harness import NativeB1, provenance

if os.getenv("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("set CUDA_VISIBLE_DEVICES='' for this CPU benchmark")

obs = {"joint_action": {"vector": np.zeros(14, dtype=np.float32)}}
answer = (np.zeros((24, 14), np.float32), {"seed": 42})
text = "dispatch measurement only"


def callback(path, obs, text, *, timed=False):
    return answer


def measure(fn, count):
    start = time.perf_counter_ns()
    for _ in range(count):
        result = fn("C", obs, text)
    elapsed = time.perf_counter_ns() - start
    assert result is answer
    return elapsed / count


host = NativeB1(callback)
session = host.session("worker", "episode")
cases = {"bare": callback, "explicit_session": session.predict, "keyed_session": host.predict}
for fn in cases.values():
    measure(fn, 500)
runs = {k: [] for k in cases}
for i in range(11):
    order = list(cases)
    for name in order[i % 3:] + order[:i % 3]:
        runs[name].append(measure(cases[name], 10000))
result = dict(signature=provenance()["signature"], calls_per_block=10000, wall_ns_per_call=runs,
              median_ns_per_call={k: statistics.median(v) for k, v in runs.items()},
              scope="CPU callback only, 11 blocks, no policy or simulator")
(BASE / "checks/dispatch_cost.json").write_text(json.dumps(result, indent=2) + "\n")
print(result["median_ns_per_call"])
