"""Whole-task leases, one immutable setting per server, ordered initial states and SQLite recovery."""

from common import OUT, SUITES, CASES, HARNESS, COMMIT, STATS, SEED, read, save, digest, canonical
from common import OFFICIAL, OFFICIAL_SHA, OFFICIAL_STATS_SHA, action_blocks
from devices import require, rendering
import argparse
import contextlib
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED


def verify_harness():
    cmd = ["git", f"--git-dir={HARNESS}/.git", f"--work-tree={HARNESS}"]
    assert subprocess.check_output(cmd + ["rev-parse", "HEAD"], text=True, cwd=HARNESS).strip() == COMMIT
    subprocess.run(cmd + ["diff", "--quiet", "HEAD", "--", "src"], check=True, cwd=HARNESS)
    import vla_eval

    assert Path(vla_eval.__file__).resolve().is_relative_to(HARNESS / "src")
    return vla_eval.__version__


def plan(case):
    from inference import initial_noise, weight_path
    from adapter.eval_libero import MAX_STEPS, SETTLING_STEPS, SUITES as BENCH

    assert BENCH == SUITES and SETTLING_STEPS == 30
    assert tuple(MAX_STEPS[s] for s in SUITES) == (400, 400, 400, 700)
    name, k, n = CASES[case]
    assert digest(STATS)==OFFICIAL_STATS_SHA
    nsha=OFFICIAL_STATS_SHA
    p=weight_path(name)
    wsha=read(OUT/f"checks/{name}_export.json")["sha256"]
    total=5 if case=="Step0" else 50
    fixed=["common.py","model06.py","inference.py","devices.py","evaluate.py","fullbench.py","adapter/harness.py","adapter/eval_libero.py","adapter/rendering.py"]
    params = dict(
        case=case,
        name=name,
        K=k,
        N=n,
        H=32,
        E=10,
        visual=30,
        action=action_blocks(case),
        commit=COMMIT,
        harness=str(HARNESS),
        version=verify_harness(),
        seed=SEED,
        settling=30,
        horizon_limits=MAX_STEPS,
        episodes=total,
        init_states=list(range(total)),
        overlap=False,
        gpu_graph=False,
        wait_ms=15,
        batch=4,
        envs=4,
        weight=str(p),
        weight_type="physical_clone" if case=="Step0" else "EMA",
        amp="bf16",
        weights="fp32",
        sha256=wsha,
        stats=nsha,
        normalization="official min/max",
        noise="CPU torch.Generator manual_seed(42) at every replan, one [1,32,7] fp32 draw replicated across sessions",
        noise_sha256=hashlib.sha256(initial_noise(1, "cpu").numpy().tobytes()).hexdigest(),
        code={str(p.relative_to(OUT)): digest(p) for p in (OUT/"src"/f for f in fixed)},
    )
    assert params["noise_sha256"] == "dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5"
    tag = canonical(params)
    jobs = [
        dict(suite=s, task=t, limit=MAX_STEPS[s], count=total, eval_id=canonical([tag, s, t])[:32])
        for t in range(10)
        for s in reversed(SUITES[-1:] if case=="Step0" else SUITES)
    ]
    return dict(config=params, id=tag, jobs=jobs)


def directory(case, job):
    return OUT / "recordings" / case / job["suite"] / f"task{job['task']:02d}"


def result_path(case, job):
    return OUT / "results" / case / job["suite"] / f"task{job['task']:02d}.json"


def db_path(case, job):
    return directory(case, job) / f"recording-{job['eval_id']}.sqlite"


def rows(path):
    done, errors = {}, []
    if not path.exists():
        return done, errors
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)) as c:
        c.row_factory = sqlite3.Row
        if not c.execute(
            "select name from sqlite_master where type='table' and name='episode_results'"
        ).fetchone():
            return done, errors
        for row in c.execute("select * from episode_results order by rowid"):
            r = dict(row)
            i = r["episode_id"]
            if r["status"] == "error":
                errors.append(r)
                continue
            assert i in range(50) and i not in done and r["status"] in ("fail", "success")
            m = json.loads(r["metrics"])
            assert (r["status"] == "success") == m["success"] and not r["failure_reason"]
            assert len(bytes.fromhex(m["initial_state_sha256"])) == 32
            done[i] = r
    return done, errors


def finish(case, job, tag):
    records, errors = rows(db_path(case, job))
    assert set(records) == set(range(job["count"]))
    episodes = []
    for i in range(job["count"]):
        r = records[i]
        m = json.loads(r["metrics"])
        assert 0 < r["steps"] <= job["limit"] and (m["success"] or r["steps"] == job["limit"])
        assert r["eval_id"] == f"{job['eval_id']}-ResumeBenchmark_{job['suite']}_task{job['task']:02d}"
        trace = directory(case, job) / "traces" / (r["eid"] + ".jsonl")
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        assert [x["physical_step"] for x in events] == list(range(0, r["steps"], 10))
        assert all(
            x["case"] == case and (x["K"], x["N"]) == CASES[case][1:] and x["plan_id"] == tag for x in events
        )
        episodes.append(dict(episode=i, steps=r["steps"], eid=r["eid"], **m))
    record = dict(
        case=case,
        plan_id=tag,
        suite=job["suite"],
        task_id=job["task"],
        trials=job["count"],
        successes=sum(int(x["success"]) for x in episodes),
        errors=len(errors),
        episodes=episodes,
        recording=str(db_path(case, job)),
    )
    p = result_path(case, job)
    if p.exists():
        assert record == read(p)
    else:
        save(p, record)


def client(case, job, url, tag):
    rendering()
    from vla_eval.protocol.numpy_codec import set_image_format
    from vla_eval.orchestrator import Orchestrator
    from vla_eval.results.export import export_eval
    import anyio

    set_image_format("raw")
    folder = directory(case, job)
    s, t, uid = job["suite"], job["task"], job["eval_id"]
    with (folder / "client.lock").open("a") as locked:
        fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done, errors = rows(db_path(case, job))

        class Remaining(Orchestrator):
            async def _run_benchmark(self, cfg):
                store = self._store
                seed = store.seed_queue

                def restore(bid, items):
                    seed(bid, items)
                    for i in done:
                        store.finish(bid, i)
                    retry = {(bid, r["episode_id"]) for r in errors if r["episode_id"] not in done}
                    if retry:
                        store.release(list(retry))

                store.seed_queue = restore
                return await super()._run_benchmark(cfg)

        p = dict(
            suite=s,
            task_id=t,
            seed=42,
            prefix=10,
            fast_render=True,
            max_steps=job["limit"],
            videos=0,
            video_root=str(folder / "videos"),
        )
        cfg = dict(
            server=dict(timeout=1500, url=url),
            output_dir=str(folder),
            benchmarks=[
                dict(
                    benchmark="fullbench:ResumeBenchmark",
                    mode="sync",
                    subname=f"{s}_task{t:02d}",
                    params=p,
                    episodes_per_task=job["count"],
                    max_steps=job["limit"],
                    recording=dict(record_step=True, record_video=False),
                )
            ],
        )
        if len(done) < job["count"]:
            save(
                folder / f"client_{time.time_ns()}.json",
                dict(
                    begin=time.time(),
                    config=cfg,
                    plan_id=tag,
                    completed=sorted(done),
                    gpu=int(os.environ["R06_GPU"]),
                    egl=int(os.environ["MUJOCO_EGL_DEVICE_ID"]),
                ),
            )
            runner = Remaining(cfg, shard_id=0, num_shards=1, eval_id=uid, no_save=False)
            anyio.run(runner.run)
        export_eval(folder, uid)
        finish(case, job, tag)
        return uid


def acquire(case, jobs):
    for job in jobs:
        if result_path(case, job).exists():
            continue
        d = directory(case, job)
        d.mkdir(parents=True, exist_ok=True)
        lease = (d / "lease").open("a")
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with (d / "client.lock").open("a") as c:
                fcntl.flock(c, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lease.close()
            continue
        if result_path(case, job).exists():
            lease.close()
            continue
        return lease, job
    return None


def make_server(case, pl, policy, i):
    from adapter.harness import WAMServer

    class Server(WAMServer):
        def predict_batch(self, obs_batch, ctx_batch):
            before = time.time()
            policy.crosscheck=case=="Step0" and any(o["physical_step"]<100 for o in obs_batch)
            result = super().predict_batch(obs_batch, ctx_batch)
            for out, ctx in zip(result, ctx_batch, strict=True):
                assert out["actions"].shape == (32, 7) and self._get_chunk_size(ctx) == 10
                key = self.sessions[ctx.session_id]
                s, t, ep = key
                event = dict(
                    self.traces[key][-1],
                    episode=ep,
                    worker=os.getpid(),
                    physical=i,
                    batch_call=self.calls,
                    plan_id=pl["id"],
                    started=before,
                    ended=time.time(),
                )
                trace = directory(case, dict(suite=s, task=t)) / "traces"
                trace.mkdir(exist_ok=True)
                with (trace / f"{ctx.episode_id}.jsonl").open("a") as f:
                    print(json.dumps(event, allow_nan=False), file=f)
            return result

    server = Server(policy, False, batch_size=4, wait_ms=15)
    assert server.query_graphs is None
    return server


def run(case):
    i = int(os.environ["R06_GPU"])
    require(i)
    rendering()
    from inference import Resident
    from vla_eval import serve_background
    from vla_eval.protocol.numpy_codec import set_image_format

    set_image_format("raw")
    pl = read(OUT / "plans" / (case + ".json"))
    assert pl == plan(case)

    server = make_server(case, pl, Resident(case), i)
    jobs=pl["jobs"][i::8] if case=="Step0" else pl["jobs"]
    pending = {}
    with (
        ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool,
        serve_background(server) as handle,
    ):
        while True:
            while len(pending) < 4:
                deal = acquire(case, jobs)
                if not deal:
                    break
                lease, job = deal
                print("claim", i, case, job, flush=True)
                future = pool.submit(client, case, job, handle.url, pl["id"])
                pending[future] = deal
            if not pending:
                break
            for future in wait(pending, return_when=FIRST_COMPLETED)[0]:
                lease, job = pending.pop(future)
                try:
                    assert future.result() == job["eval_id"]
                finally:
                    lease.close()
    print("complete", i, case, server.calls, server.requests, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--plan", action="store_true")
    options = parser.parse_args()
    if options.plan:
        file = OUT / "plans" / (options.case + ".json")
        contents = plan(options.case)
        if file.exists():
            assert read(file) == contents
        else:
            save(file, contents)
    else:
        run(options.case)
