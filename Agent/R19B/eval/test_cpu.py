"""Read-only checks for deployment sources and temporary CPU-only F fixtures."""
import os
import sys
from pathlib import Path
import subprocess
import tempfile
import inspect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eval19 import Evaluation, A13, BROOT, coverage, read, write, require, digest, signed, sha
from adapter import bind
import dispatch


def check(domain):
    ev = Evaluation(domain, "F10850")
    ev.prepare()
    require(os.environ["CUDA_VISIBLE_DEVICES"] == "", "test is CPU-only")
    state = ev.inspect()
    if ev.twin:
        with tempfile.TemporaryDirectory(dir=ROOT / "eval", prefix="test-") as tmp:
            ev.d = Path(tmp)
            (ev.d / "run").mkdir()
            q, metrics = bind(ev, check=False)
            manifest = dict(protocol=q.protocol(), model=q.receipt("F", check=False))
            sid = digest(manifest)
            try:
                dispatch.initialize(ev, q, manifest, sid, None)
            except BlockingIOError:
                require(not (ev.d / "run/eval_F.json").exists(), "publication while F10850 is active")
            q.validate(sid, check=False)
            import run as native, service
            dev = dict(id=0, uuid="no-device")
            job = native.next_gate(sid, dev, dev)
            require(job["kind"] == "step0" and job["timing"] and
                    native.choose_work(q.shards(), set(), set()) == (0, 0), "unexpected first job")
            require(service.D == ev.d and service.receipt("F", False) == manifest["model"], "wrong worker binding")
            try:
                service.receipt("E")
            except ValueError:
                pass
            else:
                raise AssertionError("unexpected E branch")
            path = ev.d / "results" / sid / "C/000-001.json"
            write(path, {})
            try:
                coverage(ev.d, sid, 100, 100)
            except ValueError:
                pass
            else:
                raise AssertionError("gap accepted")
    else:
        from gr1_protocol import validate
        doc, api = validate(ev.handoff)
        require(2 not in state["allowed_gpus"] and len(api.registry()) == 1200 and
                ev.old_sid in doc["incompatible_signatures"], "wrong GR1 admission")
        q, metrics = bind(ev, archive=True)
        layout = q.full_rows()
        require(signed(doc["layout"]["path"]) == layout and doc["reference_backend"] == q.backend(),
                "different GR1 tasks or engine")
        approved = signed(read(doc["renderer_evidence"]["path"])["cold_reset"]["path"])
        api.check_scene("003-001", approved)
        changed = dict(approved, initial_id="0" * 64)
        try:
            api.check_scene("003-001", changed)
        except ValueError:
            pass
        else:
            raise AssertionError("corrupt GR1 reset accepted")
    subprocess.run([str(A13 / "env" / q.B / "bin/python"), "-B", str(q.HERE / "check_runtime.py")],
                   env=dict(os.environ, PYTHONPATH=""), check=True)
    print(domain, state["state"], "CPU PASS", len(q.full_rows()), "scored=0")


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) == 2:
        check(sys.argv[1])
    else:
        for domain in ("robocasa_gr1", "robotwin"):
            subprocess.run([sys.executable, "-B", __file__, domain], cwd=ROOT, check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="", BENCH=domain))
