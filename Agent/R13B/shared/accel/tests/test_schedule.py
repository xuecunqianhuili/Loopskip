"""CPU-only controller regression. Source shared/env.sh shared and run with $PY."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["BENCH"] = "robotwin"
sys.path.insert(0, os.environ.get("R13B_TEST_TREE", str(Path(__file__).resolve().parents[2] / "eval")))
import run as r
import protocol as p

SID = "a" * 64


class Scheduler(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        temp = self.stack.enter_context(tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]))
        self.base = Path(temp)
        for mod in (p, r):
            for name, rel in [
                ("OUT", "."),
                ("C", "checks"),
                ("R", "run"),
                ("P", "plans"),
                ("D", "."),
                ("LOG", "logs"),
                ("CHECKS", "checks/eval"),
            ]:
                self.replace(mod, name, self.base / rel)
        (self.base / "shared/run").mkdir(parents=True)
        self.replace(r, "cuda_query", lambda: self.fail("unexpected GPU query"))
        self.replace(r, "own_mib", lambda *_: self.fail("unexpected NVML access"))
        self.replace(r, "render_map", lambda: self.fail("unexpected renderer query"))

    def replace(self, module, name, value):
        self.stack.enter_context(patch.object(module, name, value, create=True))

    def test_duplicate_lock_lifetime(self):
        for first in [0, 1]:
            stacks = [self.stack.enter_context(contextlib.ExitStack()) for _ in range(2)]
            primary = NS(lock=r.card_lock(stacks[0], 0), i=0)
            secondary = NS(lock=r.card_lock(stacks[1], 0, primary), i=0)
            stacks[first].close()
            with self.assertRaises(BlockingIOError):
                with r.locked(self.base / "shared/run/gpu0.lock", False):
                    self.fail("first exit dropped lock")
            replacement = self.stack.enter_context(contextlib.ExitStack())
            r.card_lock(replacement, 0, [primary, secondary][1 - first])
            stacks[1 - first].close()
            with self.assertRaises(BlockingIOError):
                r.card_lock(self.stack, 0)
            replacement.close()
            with r.locked(self.base / "shared/run/gpu0.lock", False):
                pass

    def test_capacity(self):
        dev = dict(id=1, uuid="GPU-1")
        row = dict(dev, jobs=[[5, "13000", "shared"]], free_mib=52000, r14c=False)
        job = dict(kind="full", device=dev)
        peers = [
            NS(job=job, proc=NS(pid=99, poll=lambda: None), samples=2, live_mib=8000, started=i)
            for i in [0, 1]
        ]
        self.assertTrue(r.admitted(job, row, [], {}))
        self.assertFalse(r.admitted(job, dict(row, free_mib=job["minimum"] - 1), [], {}))
        self.assertFalse(r.admitted(job, row, peers, {}))
        self.assertFalse(r.admitted(dict(job, kind="cold"), row, peers[:1], {}))
        peers[0].samples = 1
        self.assertFalse(r.admitted(job, row, peers[:1], {}))
        peers[0].samples = 2
        self.assertTrue(r.admitted(job, row, peers[:1], {}))
        self.assertGreater(job["required_free_mib"], job["minimum"])
        free = job["required_free_mib"]
        self.assertTrue(r.admitted(job, dict(row, free_mib=free), peers[:1], {}))
        (r.LOG / SID).mkdir(parents=True)
        (r.LOG / SID / "services.jsonl").write_text(
            r.canonical(dict(sid=SID, kind="cold", peak_mib=17000)) + "\n{"
        )
        peaks = r.previous_peaks(SID)
        self.assertEqual(peaks, {"cold": 17000})
        self.assertFalse(r.admitted(job, dict(row, free_mib=free), peers[:1], peaks))
        for tag in ["R14C", "R13B"]:
            self.assertFalse(r.admitted(job, dict(row, jobs=[[9999999, "12", tag]]), peers[:1], {}))
        self.assertFalse(r.admitted(job, dict(row, r14c=True), [], {}))
        self.assertFalse(r.admitted(job, None, peers[:1], {}))
        self.assertTrue(r.admitted(job, dict(row, jobs=[[99, "8000", "R13B"]]), peers[:1], {}))
        released = []
        for i, peer in enumerate(peers):
            peer.stop = lambda why, who=i: released.append(who)
        r.release_pressure(dev, dict(row, free_mib=3500), peers, {}, False)
        self.assertEqual(released, [1])
        r.release_pressure(dev, dict(row, free_mib=900), peers, {}, False)
        self.assertEqual(released, [1, 0, 1])

    def test_launch(self):
        # Keep the production Service, replacing the child and device queries only.
        gpu = dict(id=0, uuid="GPU-0")
        row = dict(gpu, free_mib=50000, jobs=[], r14c=False)
        peaks = {}
        calls = []

        def spawn(cmd, **opts):
            self.assertTrue(opts["start_new_session"])
            self.assertEqual(len(opts["pass_fds"]), 1)
            self.assertTrue(Path(opts["cwd"]).is_relative_to(self.base))
            os.fstat(opts["pass_fds"][0])
            calls.append(json.loads(cmd[-1]))
            return NS(pid=6000000 + len(calls), wait=lambda: 0, poll=lambda: None)

        self.replace(r, "simulator_env", lambda *_: {})
        self.replace(r, "cuda_query", lambda: [row])
        self.replace(r, "own_mib", lambda dev, pid: {pid: 11000})
        self.replace(r, "subprocess", NS(Popen=spawn, DEVNULL=None, STDOUT=None))
        (self.base / "tmp").mkdir()
        job = dict(sid=SID, cell=0, worker=0, rep=None, lane=0, kind="full", device=gpu)
        j2 = dict(job, cell=1, worker=1, lane=1)
        self.assertTrue(r.admitted(job, row, [], peaks))
        row["free_mib"] = 3000
        with self.assertRaises(BlockingIOError):
            r.Service(job, None, peaks)
        self.assertFalse(calls)
        row["free_mib"] = 50000
        with contextlib.redirect_stdout(io.StringIO()):
            first = r.Service(job, None, peaks)
            self.addCleanup(first.cleanup.close)
            for _ in range(2):
                r.observe(first, row, peaks)
            row["free_mib"] = 39000
            row["jobs"] = [[first.proc.pid, "11000", "R13B"]]
            second = r.Service(j2, first, peaks)
            self.addCleanup(second.cleanup.close)
        self.assertEqual(len(calls), 2)
        for i, job in enumerate(calls):
            self.assertEqual(job["lane"], i)
            self.assertGreaterEqual(job["admission_free_mib"], job["required_free_mib"])
            p.L.seal(p.artifact(job), {})
        self.assertTrue(first.finish())
        with self.assertRaises(BlockingIOError):
            r.card_lock(self.stack, 0)
        r.observe(second, row, peaks)
        self.assertTrue(second.finish())
        self.assertEqual(r.previous_peaks(SID), {"full": 11000})
        r.card_lock(self.stack, 0)

    def test_bad_shards(self):
        self.replace(p, "shards", lambda: [[0] for _ in range(r.NWORKERS)])
        with self.assertRaisesRegex(ValueError, "invalid frozen"):
            r.worklist(set(range(r.NWORKERS)))

    def test_twin(self):
        self.exercise("twin", 100, 5)

    def test_gr1(self):
        self.exercise("gr1", 24, 3)

    def exercise(self, b, n, cap):
        # Deliberately non-modulo, non-monotonic order to catch reassignment.
        queues = [list(reversed(range(k, n, 16))) for k in reversed(range(16))]
        for mod in [r, p]:
            self.replace(mod, "B", b)
            self.replace(mod, "TWIN", b == "twin")
            self.replace(mod, "SAMPLES", p.L.sample(b))
            self.replace(mod, "NWORKERS", len(queues))
        self.replace(p, "shards", lambda: queues)
        self.assertEqual(len(p.L.cells(b)), n)
        self.stack.enter_context(patch.dict(p.L.N, {b: 2}))
        self.stack.enter_context(patch.dict(p.L.TOTAL, {b: 2 * n}))
        self.replace(r, "timing", lambda _: {})
        flags = NS(clock=0, trained=False, peak=0, tail_first=False, head_first=False, stopping=False)
        live, completed, started, released, snapshots = [], [], [], [], []
        devices = [dict(id=i, uuid=f"GPU-{i}", vk=i, egl=i, pci=f"gpu{i}") for i in range(8)]
        qualified = {}
        calls = []
        test = self

        def tick(delta):
            flags.clock += delta
            test.assertLess(flags.clock, 5000, "deadlock")
            if flags.clock % 5:
                return
            if len(live) == cap and not flags.trained and all(s.job["kind"] == "full" for s in live):
                flags.trained = True
                flags.wait_until = flags.clock + 10
            if len(completed) >= 5 and not flags.stopping:
                flags.stopping = True
                (r.R / "stop_eval").touch()

        def waiting():
            return flags.trained and flags.clock < flags.wait_until

        def query():
            rows = []
            for d in devices:
                i = d["id"]
                here = [s for s in live if s.i == i]
                free = [58000, 54000, 26000, 62000, 62000, 62000, 3000, 70000][i] - 11000 * sum(
                    s.poll() is None for s in here
                )
                jobs = [[s.proc.pid, "9000", "R13B"] for s in here] + [[9, "4000", "shared"]]
                if i in (3, 4):
                    jobs.append([9999999, "12000", "R13B" if i == 3 else "R14C"])
                rows.append(dict(d, free_mib=free, r14c=i == 5, jobs=jobs, util=88))
            return rows

        def verify(sid, dev, primary, write_proof):
            test.assertEqual(r.next_gate(sid, dev, primary), None)
            proof = dict(device=dev, sig=sid, status="PASS")
            p.L.seal(p.gate(sid, dev) / "gate.json", proof)
            qualified[dev["uuid"]] = proof
            return proof

        class Fake:
            def __init__(self, job, peer, peaks):
                self.i = job["device"]["id"]
                self.started = flags.clock
                self.job = job
                self.live_mib = self.release = None
                self.peak_mib = self.samples = 0
                self.gpu = io.StringIO()
                self.path = "simulated"
                self.proc = NS(pid=5000000 + len(started), poll=self.poll)
                here = [s for s in live if s.i == self.i]
                test.assertIn(self.i, [0, 1, 2])
                test.assertFalse(waiting())
                test.assertLess(len(live), cap)
                test.assertEqual(here, [peer] if peer else [])
                test.assertEqual(
                    len({(s.i, s.job["lane"]) for s in live} | {(self.i, job["lane"])}), len(live) + 1
                )
                if job["kind"] == "full":
                    test.assertIn(job["device"]["uuid"], qualified)
                    worker, cell = job["worker"], job["cell"]
                    test.assertEqual(cell, next(x for x in queues[worker] if x not in completed))
                    test.assertFalse(any(s.job.get("worker") == worker for s in live))
                    if peer:
                        test.assertEqual(peer.job["kind"], "full")
                        test.assertNotEqual(self.i, 2)
                        test.assertGreaterEqual(peer.samples, 2)
                    prefix = p.L.rowfile(p.root("full", SID), "C", cell, 0)
                    if prefix.exists():
                        test.assertEqual(p.L.load(prefix), {"cell": cell, "n": 0})
                    else:
                        p.L.seal(prefix, {"cell": cell, "n": 0})
                    self.duration = [35, 15, 40, 20][worker % 4]
                else:
                    test.assertFalse(here)
                    self.duration = 5
                started.append(job)
                live.append(self)
                flags.peak = max(flags.peak, len(live))

            def poll(self):
                return 0 if self.release or flags.clock - self.started >= self.duration else None

            def stop(self, reason):
                self.release = reason
                released.append(reason)

            def finish(self):
                live.remove(self)
                if self.release:
                    return False
                j = self.job
                loc = p.gate(SID, j["device"])
                if j.get("resume_probe"):
                    p.L.seal(loc / "resumed.json", {})
                if j.get("interrupt"):
                    p.L.seal(loc / "interrupted.json", {})
                if j["kind"] == "full":
                    completed.append(j["cell"])
                    for s in live:
                        if s.i == self.i:
                            if s.started < self.started:
                                flags.tail_first = True
                            else:
                                flags.head_first = True
                p.L.seal(p.artifact(j), {})
                samples = [json.loads(t) for t in self.gpu.getvalue().splitlines()]
                test.assertTrue(samples)
                test.assertEqual(samples[-1]["peak_mib"], 11000)
                return True

        self.replace(r, "Service", Fake)
        self.replace(r, "verify_card", verify)
        self.replace(r, "verified_cards", lambda sid: calls.append(sid) or dict(qualified))
        self.replace(r, "render_map", lambda: {i: d for i, d in enumerate(devices)})
        self.replace(r, "cuda_query", query)
        self.replace(r, "own_mib", lambda dev, pid: {pid: 9000, pid + 500: 2000})
        self.replace(r, "time", NS(monotonic=lambda: flags.clock, sleep=tick))
        self.replace(r, "training_wait", waiting)
        self.replace(r, "state", lambda stage, **kw: snapshots.append(kw))
        r.R.mkdir(parents=True)
        args = NS(services=cap, gpus="0,1,2,3,4,5,6")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(r.supervise(SID, "F", args), 75)
            self.assertFalse(live)
            (r.R / "stop_eval").unlink()
            self.assertEqual(r.supervise(SID, "F", args), 0)
        self.assertTrue(flags.trained)
        self.assertEqual(flags.peak, cap)
        self.assertEqual(calls, [SID])
        self.assertFalse(live)
        self.assertIn("training priority", released)
        self.assertEqual(sorted(completed), list(range(n)))
        self.assertEqual(r.progress(SID), (set(range(n)), 2 * n))
        self.assertEqual(sum(bool(x.get("resume_probe")) for x in started), 1)
        self.assertTrue(any(y.get("peak_mib") for x in snapshots for y in x["services"].values()))
        if cap > 3:
            self.assertTrue(flags.tail_first and flags.head_first)
            self.assertTrue(any(x["lane"] == 1 for x in started))
        else:
            self.assertFalse(any(x["lane"] == 1 for x in started))


if __name__ == "__main__":
    unittest.main(verbosity=2)
