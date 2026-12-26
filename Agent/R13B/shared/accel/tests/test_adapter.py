"""CPU-only math, harness, trace and refusal checks. No CUDA or simulator qualification."""
import sys, os, contextlib, runpy
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from copy import deepcopy

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import service, metrics, fastpath
from protocol import *
import torch
import numpy as np
from experiments.robotwin.loopedwam_policy import deploy_policy as twin

assert not torch.cuda.is_available()
fixture = runpy.run_path(str(here / "harness/tests/test_native.py"))
obs, text, scene = fixture[B + "_input"]()
source = fixture["cpu_policy"](B, text)
endpoint = service.Endpoint.__new__(service.Endpoint)
endpoint.__dict__.update(vars(source))
endpoint.model_receipt = receipt("E", False)
if TWIN:
    twin.packed_image = lambda x: service.policy.prepare(B, x, text, source.device)[0]

class CpuStream:
    def wait_stream(self, s):
        pass

class CpuBody:
    """Call the actual graph body eagerly. This cannot exercise CUDA capture or performance."""
    def __init__(self):
        self.graphs = {}
        self.stream = CpuStream()
        self.capturing = False

    def active(self):
        return contextlib.nullcontext()

    def capture(self, key, fn, width, *, stream):
        assert key == "C" and width is None and stream is self.stream
        fn()
        self.graphs[key] = fn

    def launch(self, key):
        self.capturing = True
        self.graphs[key]()
        self.capturing = False

    def release(self, key):
        del self.graphs[key]

with patch.object(fastpath, "HostRank", CpuBody), patch.object(torch.cuda, "current_stream", CpuStream):
    cmd, report = fastpath.probe(endpoint, obs, text)
    assert report["step0"]["equal_tensors"] >= 130
    actual = service.worker.native(B, cmd, scene)
    predicted = endpoint.predict("C", obs, text)[0]
    assert actual.tobytes() == service.worker.native(B, predicted, scene).tobytes()
    fast = fastpath.Accelerated(endpoint, formal=True, cell=3)
    prompt = text + " test"
    altered = deepcopy(obs)
    if not TWIN:
        altered[service.policy.TEXT] = [prompt]
    endpoint.base.text.memo[service.DEFAULT_PROMPT.format(task=prompt)] = (
        torch.randn(128, 4096), torch.arange(128) < 54)
    for step, (request, phrase) in enumerate(((obs, text), (altered, prompt), (obs, text)), 1):
        fast.episode = step
        a, ma = fast.predict("C", request, phrase)
        b, mb = endpoint.predict("C", request, phrase)
        assert ma["command"] == mb["command"] and ma["noise"] == mb["noise"]
        assert fast.dispatched == fast.route.count == step
    fast.close()

assert len(full_rows()) == L.TOTAL[B]
assert sorted(x for xs in shards() for x in xs) == list(range(len(L.cells(B))))
x = {"acceleration": {"backend": metrics.BACKEND_ID, "requests": 2, "graph_replays": 2, "batch": 1, "lane": 0},
     "queries": 2}
metrics.check_accel(x)
def rejects(f):
    try:
        f()
    except (KeyError, ValueError):
        return
    raise AssertionError("did not reject")
x["acceleration"]["graph_replays"] -= 1
rejects(lambda: metrics.check_accel(x))
rejects(lambda: metrics.check_accel({}))
for scale in [0.8, 1, 1.2]:
    ls = [{"models": {"F": {"samples_ms": [1.] * 100}}, "accelerated":{"samples_ms":[scale] * 100}}] * 2
    if scale < 1:
        assert metrics.speed_gate(ls, "F")["n"] == 200
    else:
        rejects(lambda: metrics.speed_gate(ls, "F"))
print("CPU fixture PASS", BENCH, "reduced E graph body executed eagerly, harness B1",
      "shape", actual.shape, "checked tensors", report["step0"]["equal_tensors"],
      "native prefix", hashlib.sha256(actual.tobytes()).hexdigest(), "no GPU qualification")
