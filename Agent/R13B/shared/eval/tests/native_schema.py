"""CPU only. Validate compatibility using unscored R13A C files in a temporary fixture.

Legacy evidence must not pass the accelerated evaluation gate.
"""

import os, sys, tempfile
from pathlib import Path

sys.path.insert(0, os.environ["OUT"] + "/shared/eval")
import protocol as p
import metrics as m
from protocol import *

old = next((A / "checks" / B).glob("407*" if TWIN else "e88*"))
source = A / "plans" / B / old.name
model = receipt("E", False)
with tempfile.TemporaryDirectory(dir=OUT / "shared/tmp/model") as work:
    p.P = Path(work) / "plans"
    p.CHECKS = Path(work) / "checks"
    sid = "cpu-schema-only"
    dev = L.load(source / "sample.json")[0]["device"]
    loc = gate(sid, dev)
    L.seal(plan(sid) / "manifest.json", dict(model=model))
    L.seal(plan(sid) / "sample.json", L.load(source / "sample.json"))
    for cell in SAMPLES:
        f = L.logid(cell, 0) + ".json"
        L.seal(plan(sid) / "selftest" / f, L.load(source / "selftest" / f))
        step = L.load(old / "step0" / f"{cell}.json")
        step.update(hardware=dev, sig=sid)
        step["proof"].update(model, paths={"C": step["proof"]["paths"]["C"]})
        L.seal(loc / "step0" / f"{cell}.json", step)
        for r in (1, 2):
            episode = L.load(L.rowfile(old, "C", cell, 0, r))
            episode.update(hardware=dev, sig=sid, producer_pid=cell * 2 + r)
            L.seal(L.rowfile(loc, "C", cell, 0, r), episode)
        if not TWIN:
            for r in (None, 1, 2):
                d = render(sid, dev, cell, r)
                d.parent.mkdir(parents=True, exist_ok=True)
                d.symlink_to(
                    old / "render" / f"{cell}-{'all' if r is None else 'C'}-{r}", target_is_directory=True
                )
    first = sha(L.rowfile(loc, "C", 0, 0, 1))
    L.seal(loc / "interrupted.json", dict(pid=1, sha256=first))
    L.seal(loc / "resumed.json", dict(pid=100, previous=1, sha256=first))
    try:
        m.verify_card(sid, dev, dev, True)
    except KeyError as exc:
        assert exc.args[0] == "acceleration"
        assert not (loc / "gate.json").exists()
        print("PASS legacy native records cannot qualify accelerated full", B)
    else:
        raise ValueError("unaccelerated evidence was accepted")
    if not TWIN:
        try:
            m.check_render(sid, dev, SAMPLES[1], 2, 720, dev)
        except m.Drift as exc:
            assert "render" in str(exc)
            print("PASS raw renderer divergence rejected")
        else:
            raise ValueError("R13A renderer drift went undetected")
