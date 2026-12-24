"""Fixed GPU and slot per task, one immutable setting per server, ordered initial states and SQLite recovery."""

from common import OUT, SUITES, HARNESS, COMMIT, STATS, SEED, read, save, digest, canonical
from common import OFFICIAL_SHA, OFFICIAL_STATS_SHA
from eval_cases import spec, placement, RULERS, CASES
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
from concurrent.futures import ProcessPoolExecutor


def verify_harness():
    cmd = ["git", f"--git-dir={HARNESS}/.git", f"--work-tree={HARNESS}"]
    assert subprocess.check_output(cmd + ["rev-parse", "HEAD"], text=True, cwd=HARNESS).strip() == COMMIT
    subprocess.run(cmd + ["diff", "--quiet", "HEAD", "--", "src"], check=True, cwd=HARNESS)
    import vla_eval

    assert Path(vla_eval.__file__).resolve().is_relative_to(HARNESS / "src")
    return vla_eval.__version__


def plan(case):
    from inference import initial_noise
    from adapter.eval_libero import MAX_STEPS, SETTLING_STEPS, SUITES as BENCH

    assert BENCH == SUITES and SETTLING_STEPS == 30
    assert tuple(MAX_STEPS[s] for s in SUITES) == (400, 400, 400, 700)
    p, h, e, n = spec(case)
    assert digest(STATS) == OFFICIAL_STATS_SHA
    wsha = digest(p)
    if h == 32:
        assert wsha == OFFICIAL_SHA
    else:
        entry = read(OUT / "manifest.json")["files"][str(p.relative_to(OUT))]
        assert wsha == entry["sha256"] and p.stat().st_size == entry["size_bytes"]
    total = 2 if case in RULERS else 50
    fixed = ["common.py","eval_cases.py","inference.py","devices.py","evaluate.py","fullbench.py",
             "adapter/harness.py","adapter/eval_libero.py","adapter/rendering.py"]
    mapping = placement()
    params = dict(
        case=case,
        name=p.stem,
        K=4,
        N=n,
        H=h,
        E=e,
        visual=30,
        action=30*n,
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
        mujoco_offsamples=0,
        wait_ms=15,
        batch=4,
        envs=4,
        padding="independent static zero image/state, last cached task, ignored output",
        placement={f"{s}/{t}": [gpu, slot] for (s,t), (gpu,slot) in mapping.items()},
        weight=str(p),
        weight_type="official" if h == 32 else "EMA",
        amp="bf16",
        weights="fp32",
        sha256=wsha,
        stats=OFFICIAL_STATS_SHA,
        normalization="official min/max",
        noise=f"CPU torch.Generator manual_seed(42) at every replan, one [1,{h},7] fp32 draw replicated across sessions",
        noise_sha256=hashlib.sha256(initial_noise(1, "cpu", h).numpy().tobytes()).hexdigest(),
        code={str(p.relative_to(OUT)): digest(p) for p in (OUT/"src"/f for f in fixed)},
    )
    if h == 32:
        assert params["noise_sha256"] == "dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5"
    tag = canonical(params)
    jobs = [
        dict(suite=s, task=t, gpu=gpu, slot=slot, limit=MAX_STEPS[s], count=total,
             eval_id=canonical([tag, s, t])[:32])
        for (s,t), (gpu,slot) in mapping.items() if total == 50 or s == SUITES[-1]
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
    _, h, e, n = spec(case)
    records, errors = rows(db_path(case, job))
    assert not errors, "execution error rows require recovery before finalizing"
    assert set(records) == set(range(job["count"]))
    episodes = []
    for i in range(job["count"]):
        r = records[i]
        m = json.loads(r["metrics"])
        assert 0 < r["steps"] <= job["limit"] and (m["success"] or r["steps"] == job["limit"])
        assert r["eval_id"] == f"{job['eval_id']}-ResumeBenchmark_{job['suite']}_task{job['task']:02d}"
        trace = directory(case, job) / "traces" / (r["eid"] + ".jsonl")
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        assert [x["physical_step"] for x in events] == list(range(0, r["steps"], e))
        assert all(
            x["case"] == case and (x["K"], x["N"], x["H"], x["E"]) == (4,n,h,e) and
            x["plan_id"] == tag and x["inference_batch"] == 4 and x["slot"] == job["slot"] and
            x["slot"] in x["active_slots"] and x["physical"] == job["gpu"] and
            x["episode"] == i for x in events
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
    return record


def prepare_resume(case, job):
    """Keep successes and normal failures. Only interrupted/error records can be requeued."""
    path = db_path(case, job)
    if not path.exists():
        return
    # A read-write connection permits SQLite's own rollback of a hot journal.
    with contextlib.closing(sqlite3.connect(path, timeout=60)) as src:
        assert src.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        if not src.execute("SELECT name FROM sqlite_master WHERE name='episode_results'").fetchone():
            return
        orphan_query = ("FROM step_rows WHERE NOT EXISTS (SELECT 1 FROM episode_results r "
                        "WHERE r.sid=step_rows.sid AND r.eid=step_rows.eid)")
        before, errors = rows(path)
        orphans = src.execute("SELECT count(*) " + orphan_query).fetchone()[0]
        if not (errors or orphans):
            return
        saved = OUT / "review/eval_interruptions" / case / str(time.time_ns()) / path.name
        saved.parent.mkdir(parents=True, exist_ok=False)
        tmp = path.with_suffix(".recovery")
        with contextlib.closing(sqlite3.connect(tmp)) as dst:
            src.backup(dst)
            with dst:
                dst.execute("DELETE FROM episode_results WHERE status='error'")
                dst.execute("DELETE " + orphan_query)
            assert dst.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert rows(tmp) == (before, [])
        os.link(path, saved)
        save(saved.with_suffix(".json"), dict(case=case, job=job, sha256=digest(saved),
             kept=sorted(before), errors=errors, orphan_steps=orphans))
    os.replace(tmp, path)
    print("recover", saved, "errors", len(errors), "orphan_steps", orphans, flush=True)


def client(case, job, url, tag):
    assert job["gpu"] == int(os.environ["R08_GPU"])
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
        prepare_resume(case, job)
        done, errors = rows(db_path(case, job))
        assert not errors

        class Remaining(Orchestrator):
            async def _run_benchmark(self, cfg):
                store = self._store
                seed = store.seed_queue

                def restore(bid, items):
                    seed(bid, items)
                    for i in done:
                        store.finish(bid, i)
                    retry = [(bid, i) for i in range(job["count"]) if i not in done]
                    if retry:
                        store.release(retry)

                store.seed_queue = restore
                return await super()._run_benchmark(cfg)

        p = dict(
            suite=s,
            task_id=t,
            seed=42,
            prefix=spec(case)[2],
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
        assert len(done) <= job["count"]
        save(
            folder / f"client_{time.time_ns()}.json",
            dict(
                begin=time.time(),
                config=cfg,
                plan_id=tag,
                completed=sorted(done),
                gpu=int(os.environ["R08_GPU"]),
                egl=int(os.environ["MUJOCO_EGL_DEVICE_ID"]),
            ),
        )
        runner = Remaining(cfg, shard_id=0, num_shards=1, eval_id=uid, no_save=False)
        anyio.run(runner.run)
        export_eval(folder, uid)
        finish(case, job, tag)
        return uid


def slot_client(case, jobs, url, tag):
    # One process per slot. A second task on that slot only starts when
    # the first has closed its environment, session and chunk buffer.
    for job in jobs:
        if result_path(case, job).exists():
            finish(case, job, tag)
            continue
        directory(case, job).mkdir(parents=True, exist_ok=True)
        print("claim", case, job, flush=True)
        assert client(case, job, url, tag) == job["eval_id"]


def make_server(case, pl, policy, i):
    from adapter.harness import WAMServer

    class Server(WAMServer):
        def predict_batch(self, obs_batch, ctx_batch):
            before = time.time()
            result = super().predict_batch(obs_batch, ctx_batch)
            for out, ctx in zip(result, ctx_batch, strict=True):
                assert out["actions"].shape == (policy.action_horizon, 7)
                assert self._get_chunk_size(ctx) == policy.exec_prefix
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

    server = Server(policy, batch_size=4, wait_ms=15)
    assert server.query_graphs is None and server.action_ensemble == "newest"
    return server


def run(case):
    i = int(os.environ["R08_GPU"])
    require(i)
    rendering()
    from inference import Resident
    from vla_eval import serve_background
    from vla_eval.protocol.numpy_codec import set_image_format

    set_image_format("raw")
    pl = read(OUT / "plans" / (case + ".json"))
    assert pl == plan(case)

    jobs = [j for j in pl["jobs"] if j["gpu"] == i]
    slots = {(j["suite"],j["task"]): j["slot"] for j in jobs}
    policy = Resident(case, *spec(case), slots=slots)
    if i == 0:
        from inference import isolation
        report = isolation(policy)
        path = OUT / f"checks/slot_{case}.json"
        if path.exists():
            assert read(path) == report
        else:
            save(path, report)
    server = make_server(case, pl, policy, i)
    with (
        ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool,
        serve_background(server) as handle,
    ):
        futures = [pool.submit(slot_client, case, [j for j in jobs if j["slot"] == slot],
                               handle.url, pl["id"]) for slot in sorted(set(slots.values()))]
        for f in futures:
            f.result()
    print("complete", i, case, server.calls, server.requests, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=RULERS+CASES)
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
