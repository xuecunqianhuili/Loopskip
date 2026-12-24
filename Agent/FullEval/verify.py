#!/usr/bin/env python3
"""Read-only audit of one FullEval experiment. No simulator, policy, or GPU imports.

    python verify.py NAME [--partial]
    python verify.py joint_n2 --partial --history05  # old 5-per-task format test only

Starts a fresh timestamped directory in verification/NAME on each invocation.
Exit 0 = complete and internally consistent, or a partial inspection with no
hard contradictions. Exit 2 = incomplete final audit or contradictory data.
Success threshold and record integrity are separate in summary.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
try:
    import numpy as np  # optional to reproduce the evaluator's summation exactly
except ImportError:
    np = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HIST = ROOT / "experiments/2026-12-15/05-ten-hour"
REF = ROOT / "results/libero/baselines/loopedwam_e_ka4_n2"
LIMIT = dict(libero_spatial=400, libero_object=400, libero_goal=400, libero_10=700)
DEPTH = (4, 6, 9, 12, 18, 24, 30)
TIMES = ("vae_ms", "video_prefill_ms", "router_ms", "action_denoise_ms", "total_ms")
HASH = re.compile("[0-9a-f]{64}")
UTC = dt.timezone.utc


def check(ok, message):
    if not ok:
        raise ValueError(message)


def decode(s):
    def bad(x):
        raise ValueError("nonfinite JSON " + x)
    return json.loads(s, parse_constant=bad)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def mean(xs, digits=None):
    xs = list(xs)
    if not xs:
        return None
    result = float(np.mean(xs)) if np is not None else math.fsum(xs) / len(xs)
    return round(result, digits) if digits is not None else result


def compare(got, want, path):
    """Check expected leaves exactly, with a small tolerance for unrounded means."""
    if isinstance(want, dict):
        check(isinstance(got, dict), path + " expected mapping")
        for k, v in want.items():
            check(k in got, f"{path} missing {k}")
            compare(got[k], v, f"{path}.{k}")
    elif isinstance(want, list):
        check(isinstance(got, list) and len(got) == len(want), f"{path} array length")
        for i, (a, b) in enumerate(zip(got, want)):
            compare(a, b, f"{path}[{i}]")
    elif isinstance(want, float):
        check(finite(got) and math.isclose(got, want, rel_tol=1e-13, abs_tol=1e-15),
              f"{path} got {got!r} expected {want!r}")
    else:
        check(type(got) is type(want) and got == want, f"{path} got {got!r} expected {want!r}")


def wilson(successes, n):
    p, z = successes / n, 1.96
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return [round(max(0., center - half), 4), round(min(1., center + half), 4)]


def jerk(actions, n):
    if len(actions) <= n:
        return None
    if np is not None:
        return float(np.mean(np.diff(np.asarray(actions)[:, :6], n=n, axis=0)**2))
    x = [a[:6] for a in actions]
    for _ in range(n):
        x = [[b-a for a, b in zip(lo, hi)] for lo, hi in zip(x, x[1:])]
    return mean(a*a for row in x for a in row)


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def csvfile(path, rows, fields):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(
            list(fields) + [key for row in rows for key in row])))
        writer.writeheader()
        writer.writerows(rows)


def agg(trace):
    return dict(mean_action_depth=mean((d for r in trace for d in r["action_depths"]), 3),
                mean_video_depth=mean((r["video_depth"] for r in trace), 3),
                fast12_video_fraction=mean((r["video_depth"] == 12 for r in trace), 4))


def check_trace(e, cfg, ev, prefix, points):
    trace = e["trace"]
    check([r["physical_step"] for r in trace] == list(range(0, e["steps"], prefix)),
          "replanning boundaries")
    for r in trace:
        t = r["physical_step"]
        grip, delta = points[t]
        gears, video = r["action_gears"], r["video_mode"]
        check(len(gears) == cfg["steps"] and all(type(x) is int and 0 <= x <= 6 for x in gears),
              f"invalid routing at {t}")
        if cfg["mode"].isdigit():
            check(gears == [int(cfg["mode"])] * cfg["steps"], f"fixed gear mismatch at {t}")
        check(video in ("full30", "fast12") and (video != "fast12" or max(gears) <= 3),
              f"video/KV incompatibility at {t}")
        if cfg["video_mode"] != "auto":
            check(video == cfg["video_mode"], f"fixed video mismatch at {t}")
        ds = [DEPTH[g] for g in gears]
        compare(r, dict(physical_step=t, gripper_cmd=grip, contact_delta=delta,
                        video_depth=12 if video == "fast12" else 30,
                        video_gate_used=cfg["video_mode"] == "auto" and cfg["mode"] == "router",
                        action_depths=ds, mean_action_depth=float(sum(ds)/len(ds)),
                        total_action_blocks=sum(ds)), f"trace[{t}]")
        check(all(finite(r[k]) and r[k] >= 0 for k in TIMES), f"duration at {t}")
        b = r.get("inference_batch", 1 if ev["timing"] == "single" else None)
        check(type(b) is int and 1 <= b <= ev["max_batch_size"], f"batch at {t}")
        check(r.get("cuda_graph", False) is (ev["timing"] == "single_graph"), f"graph at {t}")
    compare(e, agg(trace), "episode")
    return dict(replans=len(trace), fast12=sum(r["video_depth"] == 12 for r in trace),
                action_blocks=sum(r["total_action_blocks"] for r in trace),
                batches=" ".join(str(r.get("inference_batch", 1)) for r in trace),
                routes=" ".join(str(r["video_depth"]) + "/" + "".join(map(str, r["action_gears"]))
                                for r in trace))


def task_stats(episodes):
    trace = [r for e in episodes for r in e["trace"]]
    s, n = sum(e["success"] for e in episodes), len(episodes)
    hist = Counter(g for r in trace for g in r["action_gears"])
    result = dict(successes=s, trials=n, success_rate=s/n, wilson_ci95=wilson(s, n),
                  gear_histogram=[hist[g] for g in range(7)],
                  latency_ms={k: mean((r[k] for r in trace), 3) for k in TIMES}, **agg(trace))
    for k in ("jerk_2nd_mse", "jerk_3rd_mse"):
        result["mean_" + k] = mean(e[k] for e in episodes if e[k] is not None)
    return result


def summary_stats(tasks, cfg, h, prefix):
    suites = {}
    for suite in LIMIT:
        group = [tasks[suite, i] for i in range(10)]
        s, n = (sum(r[k] for r in group) for k in ("successes", "trials"))
        suites[suite] = dict(tasks_completed=10, successes=s, trials=n, success_rate=round(s/n, 4),
            wilson_ci95=wilson(s,n), per_task_success=[round(r["success_rate"], 4) for r in group],
            mean_action_depth=mean((r["mean_action_depth"] for r in group), 3),
            mean_video_depth=mean((r["mean_video_depth"] for r in group), 3))
    rows = list(tasks.values())
    s, n = (sum(r[k] for r in rows) for k in ("successes", "trials"))
    action = mean(r["mean_action_depth"] for r in rows)
    overall = dict(successes=s, trials=n, micro_success_rate=round(s/n, 4),
                   macro_success_rate=mean((r["success_rate"] for r in suites.values()), 4),
                   wilson_ci95=wilson(s,n), mean_action_depth=round(action, 3),
                   mean_video_depth=mean((r["mean_video_depth"] for r in rows), 3),
                   action_blocks_per_chunk=round(action * cfg["steps"], 2),
                   gear_histogram=[sum(r["gear_histogram"][g] for r in rows) for g in range(7)],
                   mean_jerk_2nd_mse=mean(r["mean_jerk_2nd_mse"] for r in rows
                                          if r["mean_jerk_2nd_mse"] is not None),
                   observed_rollout_chunk_ms=mean((r["latency_ms"]["total_ms"] for r in rows), 3))
    return dict(suites=suites, overall=overall, action_horizon=h, executed_actions=prefix,
                checkpoint=cfg["checkpoint"][0], router=cfg["router"][0] if cfg["router"] else None,
                fixed_noise=not cfg["rolling_noise"], **{k:cfg[k] for k in (
                    "mode","steps","video_mode","decision_mode","epsilon","video_threshold","cost_lambda","seed")})


def read_steps(db, row, meta, prefix):
    """Validate native SQL evidence first, without using task JSON or baseline success."""
    success, n = row["status"] == "success", row["steps"]
    check(1 <= n <= meta["limit"] and (success or n == meta["limit"]), f"steps={n}")
    check(finite(row["elapsed_sec"]) and row["elapsed_sec"] >= 0, "elapsed_sec")
    compare(decode(row["context"]), dict(suite=meta["suite"], task_id=meta["task"],
            episode_idx=row["episode_id"], task_idx=0, name=row["task_name"]), "context")
    metrics = decode(row["metrics"])
    check(HASH.fullmatch(metrics["initial_state_sha256"]), "invalid initial state SHA-256")
    check(metrics["task_name"] and row["task_name"], "missing task name")
    fields, actions, points = [], [], {}
    for i, (j, body) in enumerate(db.execute(
            "SELECT step_id,fields FROM step_rows WHERE sid=? AND eid=? ORDER BY step_id",
            (row["sid"], row["eid"]))):
        check(i == j and i < n, f"step_id {j} expected {i}")
        f = decode(body)
        a, state = f["action"], f["state"]
        final = i == n-1 and success
        check(f["done"] is final and f["success"] is final and finite(f["reward"])
              and f["reward"] == int(final), f"terminal, reward or success at {i}")
        check(len(a) == 7 and len(state) == 8 and all(map(finite, a+state))
              and a[-1] in (-1., 0., 1.), f"command/state at {i}")
        check(list(struct.unpack("<7f", struct.pack("<7f", *a))) == a, f"float32 action at {i}")
        if i % prefix == 0:
            delta = 0. if i == 0 else math.dist(fields[i-1]["state"][-2:], fields[i-2]["state"][-2:])
            points[i] = (a[-1], round(delta, 5))
        fields.append(dict(step=i, **f))
        actions.append(a)
    check(len(actions) == n, f"step_rows={len(actions)} expected {n}")
    compare(metrics, dict(success=success, action_sha256=digest(b"".join(struct.pack("<7f", *a)
            for a in actions)), jerk_2nd_mse=jerk(actions, 2), jerk_3rd_mse=jerk(actions, 3)), "metrics")
    return metrics, points, fields


def check_export(dbpath, row, meta, fields):
    expected = "episodes/{}/task0000_ep{:04d}_{}.jsonl".format(
        meta["safe_name"], row["episode_id"], row["status"])
    check(row["jsonl_path"] == expected, f"JSONL index {row['jsonl_path']} expected {expected}")
    path = dbpath.parent / expected
    data = path.read_bytes()
    lines = data.splitlines()
    check(len(lines) == len(fields), f"JSONL rows {len(lines)} expected {len(fields)}")
    for i, line in enumerate(lines):
        got = decode(line)
        check(got == fields[i] and got["done"] is fields[i]["done"] and
              got["success"] is fields[i]["success"], f"SQLite != JSONL at {i}")
    return digest(data)


def sqlite_readonly(path):
    # Do not create a missing WAL index or journal, even for an active writer.
    wal, shm = (Path(str(path) + suffix) for suffix in ("-wal", "-shm"))
    if wal.exists() and not shm.exists():
        raise RuntimeError("unindexed WAL, wait for native writer to close it")
    if Path(str(path)+"-journal").exists():
        raise RuntimeError("rollback journal present, retry after commit")
    uri = path.resolve().as_uri() + "?mode=ro" + ("" if wal.exists() else "&immutable=1")
    db = sqlite3.connect(uri, uri=True, timeout=.1)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    db.execute("BEGIN")
    return db


class Audit:
    def __init__(self, args):
        self.name = args.name
        self.partial = args.partial
        self.history = args.history05
        self.n = 5 if self.history else 50
        self.result = (HIST / "outputs" if self.history else HERE / "results") / self.name
        self.record = (HIST / "runs/harness" if self.history else HERE / "recordings") / self.name
        self.path = args.plan or HERE / "plans" / f"{self.name}.json"
        self.started = dt.datetime.now(UTC)
        label = ("history05_" if self.history else "") + self.name
        self.out = HERE / "verification" / label / self.started.strftime("%Y%m%dT%H%M%S_%fZ")
        self.out.mkdir(parents=True)
        self.issues, self.dbs, self.subs, self.episodes, self.tasks = [], [], [], [], []
        self.canonical, self.derived, self.hashes, self.plan = {}, {}, {}, {}
        self.ids, self.expected_cfg, self.expected_env = {},{},{}
        self.eval_ids, self.sql_keys, self.state_keys = set(), set(), {}
        self.cfg, self.ev, self.h, self.prefix = None, None, None, None
        self.suite, self.task = "", ""
        self.summary_ok = self.plan_ok = False
        self.batches,self.calls,self.call_hist = Counter(),{},Counter()
        self.servers,self.client_ids,self.tasks_by_server = {},{},set()
        self.trace_paths, self.supplemental = set(), []
        self.benchmark = "loopskip.wam.harness:WAMBenchmark" if self.history else "fullbench:ResumeBenchmark"

    def issue(self, code, msg, ep="", db="", level="error"):
        self.issues.append(dict(level=level, code=code, suite=self.suite, task=self.task,
                                episode=ep, eval_id=db, detail=str(msg)))

    def load(self, path):
        data = path.read_bytes()
        self.hashes[str(path)] = digest(data)
        return decode(data)

    def plan_check(self):
        if self.history:
            return
        if not self.path.exists():
            self.issue("plan_missing", self.path, level="pending")
            return
        p = self.plan = self.load(self.path)
        manifest = HERE/"raw/plan.sha256"
        frozen = dict(line.split() for line in manifest.read_text().splitlines() if line.strip())
        check(frozen[self.name] == self.hashes[str(self.path)],"plan hash vs raw/plan.sha256")
        compare(p,dict(name=self.name,seed=42,settling=30,N=2,ema=True,fixed_noise=True,graphs=False,
                       precision="CUDA autocast BF16, FP32 weights"),"plan")
        check((p["H"],p["E"]) in ((32,10),(8,8)), "planned horizon")
        check(len(p["tasks"]) == 40, "plan task count")
        for r in p["tasks"]:
            s,t,i = r["suite"],r["task"],r["eval_id"]
            check(s in LIMIT and type(t) is int and 0 <= t <= 9 and (s,t) not in self.ids,
                  "plan task index")
            check(re.fullmatch("[a-f0-9]{32}",i) and i not in self.ids.values(),"plan eval_id")
            compare(r,dict(episodes=list(range(50)),max_steps=LIMIT[s]),"plan task")
            self.ids[s,t] = i
        a = p["argv"]
        expected = ["--checkpoint",p["checkpoint"],"--router",p["router"],"--mode","router",
                    "--steps",str(p["N"]),"--video-mode",p["video_mode"],"--epsilon",*map(str,p["epsilon"]),
                    "--video-threshold",str(p["video_threshold"]),"--dataset-stats",
                    "data/prepared/libero/dataset_stats.json","--text-cache","data/prepared/libero/text",
                    "--seed","42","--trials","50","--out",str(self.result),"--tag",self.name,
                    "--envs-per-gpu",str(p["envs_per_gpu"]),"--max-batch-size",str(p["max_batch_size"]),
                    "--batch-wait-ms",str(p["batch_wait_ms"]),"--fast-render"]
        compare(a,expected,"frozen argv")
        self.expected_env = dict(version=p["harness"], envs_per_gpu=p["envs_per_gpu"],
                   max_batch_size=min(p["max_batch_size"],p["envs_per_gpu"]),fast_render=True,
                   timing="batch_wall" if p["max_batch_size"] > 1 else "single",
                   reused_render_assets=True,batch_wait_ms=float(p["batch_wait_ms"]))
        self.expected_cfg = dict(mode="router",action_loops=4,steps=p["N"],epsilon=p["epsilon"],
                   video_mode=p["video_mode"],video_threshold=p["video_threshold"],tag=self.name,
                   decision_mode="error_threshold",backend="eager",cost_lambda=0.,contact_weight=25.,
                   gripper_weight=5.,oracle_family="joint",wan="checkpoints/Wan2.1-T2V-1.3B",
                   text_cache="data/prepared/libero/text")
        files = {HERE/k:v for k,v in p["source_files"].items()}
        files.update({Path(k):v for k,v in p["harness_files"].items()})
        files.update({Path(k):v for k,v in p["text"].items()})
        for k,path in (("checkpoint",Path(p["checkpoint"])),("router",Path(p["router"])),
                       ("vae",ROOT / self.expected_cfg["wan"] / "Wan2.1_VAE.pth"),
                       ("dataset_stats",ROOT / "data/prepared/libero/dataset_stats.json")):
            st = path.stat()
            self.expected_cfg[k] = [str(path.resolve()),st.st_size,st.st_mtime_ns]
            sha = p["weights"][str(path.relative_to(ROOT))]
            if k in ("checkpoint","router"):
                check(sha == p["student_sha256" if k == "checkpoint" else "router_sha256"],
                      f"plan {k} digest")
            files[path] = sha
        if not self.partial:
            for path,want in files.items():
                h = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda:stream.read(4<<20), b""):
                        h.update(block)
                self.hashes[str(path)] = h.hexdigest()
                check(h.hexdigest() == want,f"changed deployment input {path}")
        self.plan_ok = True

    def deployment(self):
        """Cross-check the frozen inputs against each resident process's startup log."""
        p = self.plan
        pre = self.load(HERE/"raw"/f"pre{p['H']}.json")
        compare(pre,{k:p[k] for k in ("H","E","N","checkpoint","router","ema","seed")},"precheck")
        events = HERE/"raw/events.jsonl"
        if not events.exists():
            self.issue("events_missing",events,level="pending")
            return
        # Other configurations can still be appending here. Never read a torn final line.
        complete = events.read_bytes().rpartition(b"\n")[0]
        for line in complete.splitlines():
            r = decode(line)
            if r.get("name") != self.name:
                continue
            kind = r["event"]
            if kind not in ("serve","assign","client_start","released"):
                continue
            g,pid = int(r["gpu"]),r["pid"]
            key = g,pid
            if kind == "serve":
                stamp = self.load(HERE/"raw"/f"smoke_{g}.json")
                compare(r,dict(student=pre["identity"],device=stamp["physical"]),"resident")
                check(stamp["cuda_uuid"] == stamp["gl_uuid"] and stamp["physical"] < 7
                      and int(stamp["visible"]) == g,"CUDA/EGL mapping")
                check(re.fullmatch(r"ws://(127\.0\.0\.1|localhost):[0-9]+/?",r["url"]),
                      "non-loopback server")
                compare(r["config"],dict(seed=42,trials=50,official=False,max_steps=None,
                        rolling_noise=False,**self.expected_cfg),"deployed config vs plan")
                self.servers[key] = dict(gpu=g,server_pid=pid,device=r["device"],url=r["url"],
                    uuid=stamp["cuda_uuid"],renderer=stamp["gl"],student=r["student"],start=r["t"])
            elif kind == "released":
                if key in self.servers:
                    self.servers[key].update(end=r["t"],reported_calls=r["calls"],
                                             reported_requests=r["requests"],peak_bytes=r["peak"])
            else:
                check(self.ids[r["suite"],r["task"]] == r["eval_id"],"assignment vs plan")
                if kind == "assign":
                    self.tasks_by_server.add((g,pid,r["eval_id"]))
                elif kind == "client_start":
                    self.client_ids.setdefault(r["eval_id"],set()).add(g)

    def read_base(self):
        ref = self.load(REF / self.suite / f"task{self.task}.json")
        compare(ref, dict(suite=self.suite, task=self.task, trials=50, seed=42), "E-Ka4")
        check([r["episode"] for r in ref["episodes"]] == list(range(50)), "E-Ka4 index")
        for r in ref["episodes"]:
            check(HASH.fullmatch(r["initial_state_sha256"]) and type(r["success"]) is bool
                  and r["seed"] == 42, f"E-Ka4 episode {r['episode']}")
        check(sum(r["success"] for r in ref["episodes"]) == ref["successes"], "E-Ka4 count")
        return ref

    def read_json(self, obj, directory, base):
        ev, cfg = obj["evaluator"], obj["run_config"]
        h, p = obj["action_horizon"], obj["executed_actions"]
        check((h, p) in ((32, 10), (8, 8)), f"invalid H/E {h}/{p}")
        compare(obj, dict(suite=self.suite, task_id=self.task, trials=self.n, seed=42), "task")
        compare(cfg, dict(seed=42, trials=self.n, official=False, max_steps=None,
                          rolling_noise=False, steps=2), "run_config")
        compare(ev, dict(framework="vla-evaluation-harness", mode="sync",
                         task_name=obj["task_name"]), "evaluator")
        if self.plan_ok:
            compare(cfg,self.expected_cfg,"run_config vs plan")
            compare(ev,dict(eval_id=self.ids[self.suite,self.task],**self.expected_env),"evaluator vs plan")
            compare(obj,dict(action_horizon=self.plan["H"],executed_actions=self.plan["E"]),"task vs plan")
        check(Path(ev["recording"]).resolve() == directory.resolve(), "wrong recording directory")
        check(ev["timing"] in ("single", "batch_wall", "single_graph") and
              1 <= ev["max_batch_size"] <= ev["envs_per_gpu"] and
              (ev["timing"] == "batch_wall") == (ev["max_batch_size"] > 1), "batch metadata")
        if base:
            compare(obj, dict(instruction=base["instruction"], task_name=base["episodes"][0]["task_name"]),
                    "task vs E-Ka4")
        runtime = {k:ev[k] for k in ("version","envs_per_gpu","max_batch_size","timing",
                                     "fast_render","reused_render_assets")}
        if self.cfg is None:
            self.cfg, self.ev, self.h, self.prefix = cfg, runtime, h, p
        check(self.cfg == cfg and self.ev == runtime and (self.h,self.prefix) == (h,p),
              "mixed configurations across tasks")
        check([e["episode"] for e in obj["episodes"]] == list(range(self.n)), "task JSON episode order")
        stats = task_stats(obj["episodes"])
        if np is None:
            # Exact decimal half-way values may differ by 1 ulp before rounding.
            trace = [r for e in obj["episodes"] for r in e["trace"]]
            for k, v in stats["latency_ms"].items():
                raw = mean(r[k] for r in trace)
                if abs(raw - obj["latency_ms"][k]) <= .000500000001:
                    stats["latency_ms"][k] = obj["latency_ms"][k]
        compare(obj, stats, "task")
        self.derived[self.suite,self.task] = stats

    def get_meta(self, db, path, ev):
        eid = path.stem.removeprefix("recording-")
        check(re.fullmatch("[a-f0-9]{32}", eid) is not None and eid not in self.eval_ids,
              "invalid/duplicate eval_id")
        self.eval_ids.add(eid)
        run, = db.execute("SELECT * FROM run_metadata")
        check(run["eval_id"] == eid, "run_metadata.eval_id")
        tag = f"{self.suite}_task{self.task:02d}"
        safe = f"{self.benchmark.rsplit(':',1)[1]}_{tag}"
        key = f"{eid}-{safe}"
        eval_row, = db.execute("SELECT * FROM eval_metadata")
        compare(dict(eval_row), dict(eval_id=key, safe_name=safe), "eval_metadata")
        meta = decode(eval_row["metadata"])
        limit = LIMIT[self.suite]
        compare(meta, dict(benchmark=safe, mode="sync", config=dict(
            benchmark=self.benchmark, mode="sync", subname=tag, max_steps=limit,
            episodes_per_task=self.n, params=dict(suite=self.suite, task_id=self.task, seed=42,
            max_steps=limit), recording=dict(record_step=True))), "metadata")
        params = meta["config"]["params"]
        prefix = params["prefix"]
        check(prefix in (8,10) and self.prefix in (None, prefix), "SQL prefix")
        if self.plan_ok:
            if eid != self.ids[self.suite,self.task]:
                self.issue("unplanned_eval_id",self.ids[self.suite,self.task],db=eid)
            compare(meta,dict(harness_version=self.plan["harness"],config=dict(
                params=dict(prefix=self.plan["E"],fast_render=True)),render=dict(requested="gpu"),
                server_info=dict(harness_version=self.plan["harness"])),"SQL vs plan")
            check(not meta["render"].get("divergent"),"render divergence")
        if ev:
            compare(meta, dict(harness_version=ev["version"], config=dict(
                params=dict(fast_render=ev["fast_render"]))), "metadata")
        shard, = db.execute("SELECT * FROM eval_shards")
        compare(dict(shard), dict(eval_id=key, shard_id=0, num_shards=1), "shard")
        check(shard["complete"] in (0,1), "shard flag")
        return dict(suite=self.suite, task=self.task, limit=limit, prefix=prefix,
                    eval_id=eid, key=key, safe_name=safe, complete=shard["complete"],
                    harness_version=meta["harness_version"], fast_render=params["fast_render"])

    def database(self, path, db, rec, ev, base):
        if not self.partial:
            check(db.execute("PRAGMA quick_check").fetchall()[0][0] == "ok", "SQLite quick_check")
        m = self.get_meta(db, path, ev)
        rec.update(m)
        eid = rec["eval_id"]
        rows = list(db.execute("SELECT rowid,* FROM episode_results ORDER BY rowid"))
        rec.update(committed=len(rows), queue=db.execute("SELECT count(*) FROM work_queue").fetchone()[0],
                   step_rows=db.execute("SELECT count(*) FROM step_rows").fetchone()[0])
        orphan = db.execute("SELECT count(*) FROM step_rows s WHERE NOT EXISTS "
            "(SELECT 1 FROM episode_results e WHERE e.sid=s.sid AND e.eid=s.eid)").fetchone()[0]
        rec.update(orphan_steps=orphan)
        if orphan:
            self.issue("orphan_steps", orphan, db=eid, level="error" if rec["complete"] else "warning")
        seen = list(dict.fromkeys(r["episode_id"] for r in rows))
        if seen != list(range(len(seen))) or len(seen) > self.n:
            self.issue("reset_order", [r["episode_id"] for r in rows], db=eid)
        if rec["complete"] and len(seen) != self.n:
            self.issue("shard_count", len(rows), db=eid)
        if not self.history or rec["queue"]:
            queue = list(db.execute("SELECT * FROM work_queue ORDER BY item"))
            rec["done"] = sum(q["done"] for q in queue)
            if len(queue) != self.n or [q["item"] for q in queue] != list(range(self.n)):
                self.issue("queue_index",len(queue),db=eid,level="error" if rec["complete"] else "pending")
            for q in queue:
                if q["eval_id"] != m["key"] or q["task_idx"] != 0 or q["shard_id"] not in (None,0) or (
                    q["done"] not in (0,1) or (q["done"] and (q["item"] not in seen or q["shard_id"] != 0))):
                    self.issue("queue_row",dict(q),q["item"],eid)
            if rec["done"] != self.n:
                self.issue("queue_unfinished",rec["done"],db=eid,level="pending")
        for r in rows:
            ep = r["episode_id"]
            key = self.suite,self.task,ep
            sub = dict(suite=self.suite, task=self.task, episode=ep, eval_id=eid,
                       rowid=r["rowid"], sid=r["sid"], eid=r["eid"], status=r["status"],
                       steps=r["steps"], elapsed_sec=r["elapsed_sec"], failure_reason=r["failure_reason"],
                       failure_detail=r["failure_detail"], jsonl_path=r["jsonl_path"],
                       selected=False, valid_sql=False, export_ok=False)
            self.subs.append(sub)
            if not (type(ep) is int and 0 <= ep < self.n and r["eval_id"] == m["key"]):
                self.issue("submission_index", r["eval_id"], ep, eid)
                continue
            if (r["sid"],r["eid"]) in self.sql_keys:
                self.issue("reused_episode_key", (r["sid"],r["eid"]), ep, eid)
            self.sql_keys.add((r["sid"],r["eid"]))
            if r["status"] not in ("success","fail") or r["failure_reason"] or r["failure_detail"]:
                sub["framework_error"] = True
                self.issue("framework", (r["status"],r["failure_reason"],r["failure_detail"]),
                           ep, eid, "warning")
                continue
            try:
                metrics, points, fields = read_steps(db, r, m, m["prefix"])
                sub.update(valid_sql=True, **metrics)
                if base:
                    compare(dict(r), dict(task_name=base["instruction"]), "SQL instruction")
                    compare(metrics, dict(task_name=base["episodes"][ep]["task_name"]), "SQL benchmark")
            except Exception as e:
                self.issue("invalid_native", e, ep, eid)
                continue
            try:
                sub.update(jsonl_sha256=check_export(path, r, m, fields), export_ok=True)
            except Exception as e:
                waiting = not ev and isinstance(e, FileNotFoundError)
                self.issue("awaiting_export" if waiting else "step_export",e,ep,eid,
                           "pending" if waiting else "error")
            if key in self.canonical:
                first = self.canonical[key][0]
                conflicts = [k for k in ("status","steps","action_sha256","initial_state_sha256")
                             if sub[k] != first[k]]
                self.issue("duplicate_conflict" if conflicts else "duplicate_identical",
                           f"keeping {first['eval_id']}, conflicts={conflicts}", ep, eid,
                           "error" if conflicts else "warning")
                sub.update(duplicate_of=first["eval_id"])
            else:
                sub["selected"] = True
                self.canonical[key] = (sub, metrics, points, m["prefix"], r["task_name"])

    def native_aggregate(self,directory,ev):
        tag = f"{self.suite}_task{self.task:02d}"
        safe = f"{self.benchmark.rsplit(':',1)[1]}_{tag}"
        agg = self.load(directory/(safe+"_aggregate.json"))
        compare(agg,dict(benchmark=safe,mode="sync",harness_version=ev["version"],
                eval_id=ev["eval_id"]+"-"+safe,seed=42,num_episodes_total=self.n,num_errors=0),
                "native aggregate")
        check(not agg.get("partial") and not agg.get("queue_unfinished"),"partial aggregate")
        task, = agg["tasks"]
        compare(task,dict(num_episodes=self.n),"aggregate task")
        check([e["episode_id"] for e in task["episodes"]] == list(range(self.n)), "aggregate order")
        for i,e in enumerate(task["episodes"]):
            sub,metrics,_,_,name = self.canonical[self.suite,self.task,i]
            compare(e,dict(suite=self.suite,task_id=self.task,episode_idx=i,task_idx=0,name=name,
                    metrics=metrics,steps=sub["steps"],elapsed_sec=sub["elapsed_sec"]),f"aggregate[{i}]")
            if (sub["sid"],sub["eid"]) != (e["sid"],e["eid"]):
                self.issue("aggregate_uses_duplicate",e["eid"],i,sub["eval_id"],"warning")
        compare(task,dict(task=name),"aggregate task")
        rate = sum(e["metrics"]["success"] for e in task["episodes"]) / self.n
        compare(agg,dict(mean_success=rate),"aggregate rate")
        compare(task,dict(mean_success=rate),"aggregate task rate")

    def trace_file(self,sub,e):
        path = self.record/self.suite/f"task{self.task:02d}"/"traces"/(sub["eid"]+".jsonl")
        data = path.read_bytes()
        self.trace_paths.add(path)
        self.hashes[str(path)] = digest(data)
        trace = [decode(line) for line in data.splitlines()]
        if e is not None:
            check(trace == e["trace"],"task trace differs from independent per-eid server log")
        self.add_calls(trace,sub["eid"],sub["eval_id"],True)
        return trace

    def add_calls(self,trace,eid,uid,selected):
        for r in trace:
            g,pid,call,batch = (r[k] for k in ("gpu","server_pid","batch_call","inference_batch"))
            check(type(g) is int and 0 <= g <= 5 and type(pid) is int and pid > 0
                  and type(call) is int and call > 0 and finite(r["end"]), "batch provenance")
            if self.plan_ok:
                server = self.servers.get((g,pid))
                check(server and server["start"] <= r["end"] <= server.get("end",float("inf")),
                      f"missing resident process {g}/{pid}")
                check((g,pid,uid) in self.tasks_by_server and
                      g in self.client_ids.get(uid,()), "unassigned server or client")
            key = g,pid,call
            record = self.calls.setdefault(key,dict(gpu=g,server_pid=pid,batch_call=call,
                                      reported=batch,observed=0,selected=0,episodes=[]))
            check(record["reported"] == batch, "inconsistent actual batch")
            check(eid not in record["episodes"],"same episode twice in one inference batch")
            record["observed"] += 1
            record["selected"] += int(selected)
            record["episodes"].append(eid)

    def remaining_calls(self):
        """Account for in-flight and aborted peers of submitted requests, never as episodes."""
        if not self.plan_ok:
            return
        known = {s["eid"]:s["status"] for s in self.subs}
        for path in sorted(self.record.glob("*/task*/traces/*.jsonl")):
            if path in self.trace_paths:
                continue
            try:
                s,t = path.relative_to(self.record).parts[:2]
                uid = self.ids[s,int(t[4:])]
                data = path.read_bytes()
                self.hashes[str(path)] = digest(data)
                trace = [decode(line) for line in data.rpartition(b"\n")[0].splitlines()]
                self.add_calls(trace,path.stem,uid,False)
                self.supplemental.append(dict(eval_id=uid,eid=path.stem,path=str(path),requests=len(trace),
                        submission=known.get(path.stem,"not committed")))
            except Exception as e:
                self.issue("unselected_trace",f"{path}: {e}",level="warning")
        if self.supplemental:
            self.issue("unselected_traces",len(self.supplemental),level="warning")
        for k,r in self.servers.items():
            calls = [b for key,b in self.calls.items() if key[:2] == k]
            r.update(trace_calls=len(calls),trace_requests=sum(b["observed"] for b in calls))
            if "end" in r and (r["reported_calls"] != r["trace_calls"] or
                               r["reported_requests"] != r["trace_requests"]):
                self.issue("released_counts",str(r),level="warning" if self.partial else "error")

    def reconcile(self, ep, obj, base):
        key = self.suite,self.task,ep
        row = dict(suite=self.suite,task=self.task,episode=ep,status="missing",
                   export_ok=False, trace_ok=False, task_episode_ok=False, hash_match=None)
        self.episodes.append(row)
        if base:
            b = base["episodes"][ep]
            row.update(eka4_sha256=b["initial_state_sha256"],eka4_success=b["success"])
        if key not in self.canonical:
            return
        sub, metrics, points, prefix, name = self.canonical[key]
        row.update({k:sub[k] for k in ("status","eval_id","steps","sid","eid","jsonl_path",
                        "export_ok","initial_state_sha256","action_sha256","success","elapsed_sec")})
        state = metrics["initial_state_sha256"]
        if (self.suite,self.task,state) in self.state_keys:
            self.issue("repeated_state", self.state_keys[self.suite,self.task,state], ep, sub["eval_id"])
        self.state_keys[self.suite,self.task,state] = ep
        if base:
            row["hash_match"] = state == row["eka4_sha256"]
            if not row["hash_match"]:
                self.issue("eka4_hash", f"{state} != {row['eka4_sha256']}", ep, sub["eval_id"])
            else:
                row["pair"] = {(True,True):"both_success", (True,False):"new_failure",
                               (False,True):"rescue", (False,False):"both_fail"}[
                                    row["eka4_success"], row["success"]]
        if not obj and (self.history or not self.plan_ok):
            return
        try:
            e = obj["episodes"][ep] if obj else None
            if e:
                compare(e, dict(episode=ep,seed=42,steps=sub["steps"], **metrics), "task vs native")
                compare(obj, dict(instruction=name,task_name=metrics["task_name"],executed_actions=prefix),
                        "identity")
                row["task_episode_ok"] = True
            if not self.history:
                trace = self.trace_file(sub,e)
                if not obj:
                    e = dict(trace=trace,steps=sub["steps"],**agg(trace))
            row.update(check_trace(e, obj["run_config"] if obj else self.expected_cfg,
                       obj["evaluator"] if obj else self.expected_env, prefix, points))
            row["trace_ok"] = True
            self.batches.update(r.get("inference_batch",1) for r in e["trace"])
        except Exception as e:
            self.issue("episode_json", e, ep, sub["eval_id"])

    def task_check(self):
        task = f"task{self.task:02d}"
        directory = self.record / self.suite / task
        path = self.result / self.suite / (task + ".json")
        base, obj, ev = None,None,None
        try:
            base = self.read_base()
        except Exception as e:
            self.issue("baseline", e)
        if not path.is_file():
            self.issue("task_json_missing",path,level="pending")
        else:
            try:
                obj = self.load(path)
                ev = obj["evaluator"]
                self.read_json(obj,directory,base)
            except Exception as e:
                self.issue("task_json",e)
                if not isinstance(ev,dict):
                    ev = None
        # Single sequential task owner. A closed attempt's final mtime precedes
        # the first write to its successor. Ties must never pick a winner silently.
        dbs = sorted(directory.glob("recording-*.sqlite"),key=lambda p:(p.stat().st_mtime_ns,p.name))
        attempts = []
        if not dbs:
            self.issue("database_missing",directory,level="pending")
        for path in dbs:
            rec = dict(suite=self.suite,task=self.task,eval_id=path.stem.removeprefix("recording-"),
                       path=str(path),mtime_ns=path.stat().st_mtime_ns)
            if attempts and rec["mtime_ns"] == attempts[-1]["mtime_ns"]:
                self.issue("attempt_order_ambiguous",path)
            self.dbs.append(rec)
            attempts.append(rec)
            try:
                with closing(sqlite_readonly(path)) as db:
                    self.database(path,db,rec,ev,base)
                if path.stat().st_mtime_ns != rec["mtime_ns"]:
                    self.issue("db_changed",path,level="pending")
            except Exception as e:
                self.issue("database", f"{type(e).__name__} {e}", db=rec["eval_id"],
                           level="pending" if self.partial and not obj else "error")
        if ev:
            final = [r for r in attempts if r["eval_id"] == ev.get("eval_id")]
            if len(final) != 1 or not final[0].get("complete"):
                self.issue("task_eval_id", ev.get("eval_id"))
            try:
                if not self.history:
                    compare(ev,dict(recorded_errors=sum(bool(sub.get("framework_error"))
                                for sub in self.subs if sub["eval_id"] == ev["eval_id"])), "errors")
                self.native_aggregate(directory,ev)
            except Exception as e:
                self.issue("native_aggregate",e)
        for r in attempts:
            if not r.get("complete"):
                level = "warning" if ev and r["eval_id"] != ev.get("eval_id") else "pending"
                self.issue("unfinished_shard",r["path"],db=r["eval_id"],level=level)
        start = len(self.episodes)
        for ep in range(self.n):
            self.reconcile(ep,obj,base)
        rows = self.episodes[start:]
        c = counts(rows)
        if c["missing"]:
            self.issue("missing",c["missing"],level="pending")
        self.tasks.append(dict(suite=self.suite,task=self.task,json_ok=(self.suite,self.task) in self.derived,
                          db_count=len(dbs),json_eval_id=ev.get("eval_id") if ev else "",**c))

    def run(self):
        try:
            self.plan_check()
        except Exception as e:
            self.issue("plan",e)
        if self.plan_ok:
            try:
                self.deployment()
            except Exception as e:
                self.issue("deployment",e)
        for suite in LIMIT:
            for task in range(10):
                self.suite,self.task = suite,task
                try:
                    self.task_check()
                except Exception as e:
                    self.issue("task_unreadable",f"{type(e).__name__} {e}")
                    done = {r["episode"] for r in self.episodes if r["suite"] == suite and r["task"] == task}
                    for ep in range(self.n):
                        if ep not in done:
                            self.episodes.append(dict(suite=suite,task=task,episode=ep,status="missing",
                                export_ok=False,trace_ok=False,task_episode_ok=False,hash_match=None))
        self.suite,self.task = "",""
        for source,glob in ((self.result,"*/task*.json"),(self.record,"*/task*/recording-*.sqlite")):
            for path in source.glob(glob):
                parts = path.relative_to(source).parts
                if parts[0] not in LIMIT or not re.fullmatch(r"task0[0-9]",Path(parts[1]).stem):
                    self.issue("unexpected_task",path)
        path = self.result / "summary.json"
        if not path.is_file():
            self.issue("summary_missing",path,level="pending")
        elif len(self.derived) != 40:
            self.issue("summary_unverified","incomplete task records",level="pending")
        else:
            try:
                obj = self.load(path)
                expected = summary_stats(self.derived,self.cfg,self.h,self.prefix)
                expected.update(experiment_tag=self.cfg["tag"] or self.name)
                check(set(obj["suites"]) == set(LIMIT), "summary suite list")
                compare(obj, expected, "summary")
                self.summary_ok = True
            except Exception as e:
                self.issue("summary",e)
        if not self.history and not self.plan_ok:
            self.issue("deployment_unverified",self.path,level="pending")
        self.remaining_calls()
        for b in self.calls.values():
            if b["reported"] != b["observed"]:
                # An unfinished or retried session may share a call with a committed episode.
                self.issue("incomplete_batch",str(b),level="warning" if self.partial or
                           any(s.get("framework_error") for s in self.subs) else "error")
            self.call_hist[b["reported"]] += 1
            b["episodes"] = " ".join(b["episodes"])
        return self.save()

    def save(self):
        level_counts = Counter(r["level"] for r in self.issues)
        total = counts(self.episodes)
        valid = (not self.partial and self.plan_ok and self.summary_ok and
                 not level_counts["error"] and not level_counts["pending"] and total["verified"] == 2000)
        errors = [r for r in self.subs if r.get("framework_error")]
        s = dict(name=self.name, mode="05-format-test" if self.history else
                 "partial" if self.partial else "final",started=self.started.isoformat(),
                 finished=dt.datetime.now(UTC).isoformat(), output=str(self.out),
                 complete_verified=valid, reached_1970=total["success"] >= 1970 if valid else None,
                 plan_ok=self.plan_ok, summary_ok=self.summary_ok,
                 deployment_files_rehashed=self.plan_ok and not self.partial,
                 plan=str(self.path) if not self.history else None,planned_batch_wait_ms=self.plan.get("batch_wait_ms"),
                 verified_task_summaries=len(self.derived), n_databases=len(self.dbs),
                 n_native_submissions=len(self.subs), framework_errors=len(errors),
                 unresolved_framework_errors=sum((r["suite"],r["task"],r["episode"]) not in self.canonical
                                                 for r in errors),
                 duplicate_submissions=sum(bool(r.get("duplicate_of")) for r in self.subs),
                 issues=level_counts, issue_codes=Counter(r["code"] for r in self.issues),
                 total=total, suites={suite:counts([r for r in self.episodes if r["suite"] == suite])
                                     for suite in LIMIT}, H=self.h,E=self.prefix,
                 run_config=self.cfg,runtime=self.ev,request_batch_histogram=self.batches,
                 predict_batch_histogram=self.call_hist,
                 predict_batch_mean=mean(b["reported"] for b in self.calls.values()),
                 batch_scope="predict_batch includes all persisted calls, request_batch only selected episodes",
                 unselected_trace_files=len(self.supplemental),
                 counted_from="First valid episode_results submission by sequential task DB mtime_ns, rowid",
                 caveat="Full pre-action simulator state and original policy chunk not stored. "
                        "Hash pairing uses recorded initial_state_sha256. Post-action state, "
                        "commands, step flags, route metadata and first grip at each replan are audited.")
        csvfile(self.out/"episodes.csv",self.episodes,["suite","task","episode","status"])
        csvfile(self.out/"submissions.csv",self.subs,["suite","task","episode","eval_id","selected"])
        csvfile(self.out/"databases.csv",self.dbs,["suite","task","eval_id","path","complete"])
        csvfile(self.out/"issues.csv",self.issues,["level","code","suite","task","episode","eval_id","detail"])
        csvfile(self.out/"tasks.csv",self.tasks,["suite","task"])
        csvfile(self.out/"batches.csv",self.calls.values(),["gpu","server_pid","batch_call","reported","observed"])
        csvfile(self.out/"servers.csv",self.servers.values(),["gpu","server_pid","device","uuid","url"])
        csvfile(self.out/"unselected_traces.csv",self.supplemental,["eval_id","eid","path","requests","submission"])
        csvfile(self.out/"inputs.csv",[dict(path=k,sha256=v) for k,v in self.hashes.items()],["path","sha256"])
        (self.out / "summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
        print(json.dumps({k:s[k] for k in ("mode","complete_verified","reached_1970","plan_ok","summary_ok",
                  "framework_errors","duplicate_submissions","total","issue_codes","output")}))
        return 0 if valid or (self.partial and not level_counts["error"]) else 2


def counts(rows):
    return dict(expected=len(rows),success=sum(r["status"] == "success" for r in rows),
                fail=sum(r["status"] == "fail" for r in rows),missing=sum(r["status"] == "missing" for r in rows),
                sql_valid=sum(r["status"] != "missing" for r in rows),
                export_ok=sum(r["export_ok"] for r in rows), trace_ok=sum(r["trace_ok"] for r in rows),
                verified=sum(r["trace_ok"] and r["task_episode_ok"] and r["export_ok"]
                             and r["hash_match"] is True for r in rows),
                physical_steps=sum(r.get("steps",0) for r in rows),replans=sum(r.get("replans",0) for r in rows),
                hash_match=sum(r["hash_match"] is True for r in rows),
                hash_mismatch=sum(r["hash_match"] is False for r in rows),
                **{k:sum(r.get("pair") == k for r in rows)
                   for k in ("both_success","new_failure","rescue","both_fail")})


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("name", metavar="NAME")
    arg.add_argument("--partial",action="store_true",help="inspect without certifying")
    arg.add_argument("--history05",action="store_true",help="05-ten-hour read-only 5-episode parser test")
    arg.add_argument("--plan",type=Path)
    args = arg.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*",args.name):
        arg.error("NAME must be a single directory name")
    if args.history05 and not args.partial:
        arg.error("--history05 requires --partial")
    sys.exit(Audit(args).run())
