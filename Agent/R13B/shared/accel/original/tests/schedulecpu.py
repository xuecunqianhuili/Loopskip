"""Non-GPU scheduler test using local temp storage and simulated process exits."""

import sys, os, tempfile, io, types, copy
from pathlib import Path

sys.path.insert(0, os.environ["OUT"] + "/shared/eval")
import run as r
import protocol as p
import metrics as m
from protocol import *

with tempfile.TemporaryDirectory(dir=OUT / "shared/tmp/model") as tmp:
    for module in [p, r, m]:
        module.C = Path(tmp) / "checks"
        module.R = Path(tmp) / "run"
        module.P = Path(tmp) / "plans"
        module.D = Path(tmp)
        module.LOG = Path(tmp) / "logs"
        module.CHECKS = module.C / "eval"
    r.time = types.SimpleNamespace(monotonic=lambda: count * 5.0, sleep=lambda t: None)
    L.N[B] = 2
    L.TOTAL[B] = len(L.cells(B)) * 2
    gpus = [dict(id=i, uuid=f"GPU-{i}", vk=i, egl=i, pci=f"gpu{i}") for i in range(8)]
    r.timing = lambda sid: {}
    r.render_map = lambda: {i: g for i, g in enumerate(gpus)}
    count = 0

    def query():
        global count
        count += 1
        assert count < 250
        return [dict(g, free_mib=20000, r14c=bool(g["id"] == 7)) for g in gpus]

    r.cuda_query = query
    r.training_wait = lambda: count == 11
    r.verify_card = lambda s, d, primary, write_proof: dict(device=d)
    seen = []
    completed = []

    class Fake:
        def __init__(self, job):
            self.job = job
            self.release = None
            self.proc = types.SimpleNamespace(pid=5, poll=lambda: 0)
            self.gpu = io.StringIO()
            self.path = "test"
            assert job["device"]["id"] != 7
            seen.append((count, copy.deepcopy(job)))

        def finish(self):
            if self.release:
                return False
            j = self.job
            loc = gate(j["sid"], j["device"])
            if j.get("resume_probe"):
                L.seal(loc / "resumed.json", {})
            if j.get("interrupt"):
                L.seal(loc / "interrupted.json", {})
            if j["kind"] == "full":
                for i in range(L.N[B] - 1):
                    L.seal(L.rowfile(root("full", j["sid"]), "C", j["cell"], i), {})
            L.seal(artifact(j), {})
            if j["kind"] == "full":
                completed.append(j["cell"])
            return True

        def stop(self, why):
            self.release = why

    r.Service = Fake
    rc = r.supervise("a" * 64, "F", types.SimpleNamespace(services=8, gpus=None))
    assert rc == 0
    assert sorted(completed) == list(range(len(L.cells(B))))
    for c in range(count):
        fi = [x["cell"] % 8 for t, x in seen if t == c and x["kind"] == "full"]
        assert len(fi) == len(set(fi))
    assert sum(bool(j.get("resume_probe")) for _, j in seen) == 1
    print(
        "PASS CPU scheduling",
        B,
        len(completed),
        "cells, R14C exclusion, training pressure, gate, interruption, B1 worker uniqueness",
    )
