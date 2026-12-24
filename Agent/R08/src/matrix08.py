"""Resume at task/episode boundaries. Close both ruler runs before any 2,000 trial case."""
import contextlib
import json
import hashlib
import os
import sqlite3
import subprocess
import time
from collections import Counter

import numpy as np

from common import OUT, LOG, C, read, save
from devices import env_for, snapshot, now
from eval_cases import RULERS, B0, H8
from evaluate import db_path, rows, finish, result_path


def immutable(path, record):
    if path.exists():
        assert record == read(path), path
    else:
        save(path, record)


def run(case):
    if case not in RULERS:
        assert read(C / "deterministic_ruler.json")["status"] == "PASS"
    from early08 import SUPPLEMENT
    entry = "src/early08.py" if case == SUPPLEMENT else "src/evaluate.py"
    cmd = [os.environ["EASY"], entry, case]
    subprocess.run(cmd + ["--plan"], check=True)
    plan = read(OUT / "plans" / (case + ".json"))
    jobs = plan["jobs"]
    size = sum(j["count"] for j in jobs)
    assert size == (20 if case in RULERS else 2000)
    path = LOG / f"eval_{case}_times.json"
    if not path.exists():
        save(path, dict(started=time.time()))
    start = read(path)["started"]
    for attempt in range(3):
        todo = sorted({j["gpu"] for j in jobs if not result_path(case, j).exists()})
        if not todo:
            break
        while True:
            devices = snapshot()["devices"]
            free = {d["id"]: d.get("available_mib",0) for d in devices}
            if min(free[g] for g in todo) >= 15*1024:
                break
            print(now(), "waiting for memory", case, free, flush=True)
            time.sleep(60)
        processes = []
        try:
            for i in todo:
                with (LOG / f"eval_{case}_{i}.log").open("a") as f:
                    print("start", case, now(), i, attempt, file=f, flush=True)
                    processes.append(subprocess.Popen(cmd, env=env_for([i]), stdout=f, stderr=f))
            while any(p.poll() is None for p in processes):
                time.sleep(15)
                status = [p.poll() for p in processes]
                try:
                    count = sum(len(rows(db_path(case,j))[0]) for j in jobs)
                except sqlite3.OperationalError as e:
                    print(now(), "progress read", e, flush=True)
                    continue
                elapsed = time.time() - start
                print(now(), case, count, size, "elapsed", round(elapsed),
                      "eta_s", round(elapsed*(size-count)/count) if count else None,
                      "workers", status, flush=True)
            if all(p.returncode == 0 for p in processes):
                break
            print(now(), "worker errors", case, [p.returncode for p in processes], flush=True)
        finally:
            for p in processes:
                if p.poll() is None:
                    p.terminate()
            for p in processes:
                p.wait()
    totals = Counter()
    failed = 0
    for job in jobs:
        record = finish(case, job, plan["id"])
        totals[job["suite"]] += record["successes"]
        failed += record["errors"]
    if not read(path).get("ended"):
        save(path, dict(started=start, ended=time.time(), total=size, counts=dict(totals), errors=failed))
    print(now(), case, totals, sum(totals.values()), "wall_s", read(path)["ended"]-start, "errors", failed)
    assert failed == 0 and all(read(C/f"slot_{case}.json")["identical"])
    return sum(totals.values())


def ruler_rows(case):
    data = {}
    plan = read(OUT / "plans" / (case + ".json"))
    for job in plan["jobs"]:
        cache = read(result_path(case, job))
        with contextlib.closing(sqlite3.connect(db_path(case, job).as_uri()+"?mode=ro", uri=True)) as con:
            for ep in cache["episodes"]:
                query = "SELECT fields FROM step_rows WHERE eid=? ORDER BY step_id"
                x = np.asarray([json.loads(f)["action"] for (f,) in con.execute(query, (ep["eid"],))], "<f4")
                assert x.shape == (ep["steps"],7) and np.isfinite(x).all()
                assert hashlib.sha256(x.tobytes()).hexdigest() == ep["action_sha256"]
                data[job["task"],ep["episode"]] = (ep,x.view("<u4"))
    return data


def compare_rulers():
    a, b = map(ruler_rows, RULERS)
    assert a.keys() == b.keys() and len(a) == 20
    plan1, plan2 = [read(OUT / f"plans/{case}.json")["config"] for case in RULERS]
    assert {**plan1, "case": "Ruler2"} == plan2
    def pixels(case,task,episode):
        root=OUT/'recordings'/case/'libero_10'/f'task{task:02d}'/'traces'
        return [json.loads(line)['rgb_sha256'] for line in (root/(episode['eid']+'.jsonl')).read_text().splitlines()]
    pairs = []
    for task, idx in sorted(a):
        (u, x), (v, y) = a[task,idx], b[task,idx]
        m = min(len(x),len(y))
        same = np.all(x[:m] == y[:m], axis=1)
        rgb_same=pixels(RULERS[0],task,u)==pixels(RULERS[1],task,v)
        pairs.append(dict(rgb_identical=rgb_same,task_id=task, init_state=idx, wins=[u["success"],v["success"]],
                          hashes=[u["initial_state_sha256"],v["initial_state_sha256"]],
                          action_hashes=[u["action_sha256"],v["action_sha256"]],
                          first=bool(same[0]), trajectory=bool(same.all() and len(x)==len(y)),
                          lengths=[len(x),len(y)], compared_steps=m, equal_steps=int(same.sum())))
    init = sum(x["hashes"][0] == x["hashes"][1] for x in pairs)
    first = sum(x["first"] for x in pairs)
    trajectories = sum(x["trajectory"] for x in pairs)
    wins = [sum(int(x["wins"][i]) for x in pairs) for i in range(2)]
    different = sum(x["wins"][0] != x["wins"][1] for x in pairs)
    rgb=sum(x['rgb_identical'] for x in pairs)
    passed = init == first == trajectories == rgb == 20 and different == 0
    result = dict(status="PASS" if passed else "FAIL", sha256=plan1["sha256"], total=len(pairs),
                  H=32, E=8, N=5, batch=4, seed=42, suite="libero_10", init_identical=init,
                  mujoco_offsamples=0,rgb_identical=rgb,
                  first_identical=first, trajectory_identical=trajectories, successes=wins,
                  success_difference=wins[1]-wins[0], success_discordant=different,
                  first_bitwise_rate=first/20, trajectory_bitwise_rate=trajectories/20,
                  compared_steps=sum(x["compared_steps"] for x in pairs),
                  bitwise_equal_steps=sum(x["equal_steps"] for x in pairs), pairs=pairs)
    immutable(C / "deterministic_ruler.json", result)
    print("ruler", result["status"], "first", first, "trajectories", trajectories, "wins", wins)
    assert passed, "ruler drift, full evaluation forbidden"


def matrix():
    from early08 import reserve
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with reserve():
        return run_matrix()


def run_matrix():
    from early08 import SUPPLEMENT
    for case in RULERS:
        run(case)
    compare_rulers()
    # Prioritize the newly exported ep30 EMA. Revalidate all completed early runs.
    last = H8[-1]
    assert last == "H8_ep30_N5"
    ep30 = run(last)
    run(SUPPLEMENT)
    totals = {case: ep30 if case == last else run(case) for case in H8}
    winner = max(reversed(H8), key=totals.get)
    sha = read(OUT / f"plans/{winner}.json")["config"]["sha256"]
    immutable(C / "winner.json", dict(case=winner, successes=totals[winner], sha256=sha, totals=totals,
                                     selection="total successes out of 2000, later epoch breaks ties"))
    # The stage report runs on CPU while the two official controls are being evaluated.
    with (LOG / "interim30.log").open("a") as log:
        report = subprocess.Popen([os.environ["TRAIN"], "src/interim08.py", "publish", "30"],
                                  stdout=log, stderr=log)
        try:
            for case in B0:
                run(case)
        finally:
            status = report.wait()
            if status:
                print(now(), "interim report failed", status, "see logs/interim30.log", flush=True)
    run("H8_best_N2")
    if not (OUT / "latency_benchmark.json").exists():
        assert 0 in snapshot()["eligible"]
        subprocess.run([os.environ["EASY"], "src/inference.py", "latency"], check=True, env=env_for([0]))
