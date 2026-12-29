"""One immutable shard, fresh CPU and GPU processes for each cold trial."""

import os, sys, socket, time, traceback, statistics
from multiprocessing.connection import Connection
from ledger import *
import numpy as np
from resources import gpus


def native(b, cmd, meta):
    if b == "twin":
        return np.array(cmd, copy=True)
    ans = np.zeros((12, 29), np.float64)
    names = dict(
        left="left_arm", right="right_arm", left_gripper="left_hand", right_gripper="right_hand", torso="waist"
    )
    used = []
    for group, (start, end) in meta["control_slices"].items():
        ans[:, start:end] = cmd["action." + names[group]][0]
        used.extend(range(start, end))
    check(sorted(used) == list(range(29)), "GR1 control ordering")
    return ans


def latency(policy, path, obs, text):
    import torch

    samples = []
    for j in range(22):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        policy.predict(path, obs, text, timed=True)
        torch.cuda.synchronize()
        if j >= 2:
            samples.append((time.perf_counter_ns() - start) * 1e-6)
    return dict(
        samples_ms=samples,
        mean_ms=np.mean(samples),
        p50_ms=np.percentile(samples, 50),
        p95_ms=np.percentile(samples, 95),
    )


def describe(b, obs, detailed=False):
    import hashlib

    def snap(x):
        if isinstance(x, dict):
            return {k: snap(v) for k, v in x.items()}
        a = np.asarray(x)
        check(a.dtype.kind != "O", "invalid observation")
        return [a.dtype.str, list(a.shape), hashlib.sha256(a.tobytes()).hexdigest()]

    fields = snap(obs)
    return fields if detailed else digest(fields)


def records(b, base, cell, route, rep, device, kind, policy=None, episodes=1):
    from policy13 import StaticPolicy, info
    import torch

    sig = base.name
    formal = kind == "full"
    step0 = kind == "step0"
    task, cond = cells(b)[cell]
    root = runroot(b, sig, kind)
    check(episodes in (1,2,4,5) and (episodes==1 or kind=="cold"),"invalid prefix probe")
    n=N[b] if formal else episodes
    rowset=load(base / ("layout.json" if formal or episodes>1 else "sample.json"))
    rows={r["trial"]:r for r in rowset if r["cell"]==cell and r["trial"]<n}
    check(len(rows) == n and rows[0]["device"] == device, "wrong fixed shard")

    def path(i):
        return rowfile(root, route, cell, i, rep) if not step0 else root / "step0" / f"{cell}.json"

    def scene_file(i):
        return base / ("full" if formal else "selftest") / (logid(cell, i) + ".json")

    start = 0
    previous=None
    if kind=="cold" and episodes>1 and rep==1 and not path(n-1).exists():
        # Require a genuinely continuous reference, even if the host previously
        # preempted it. Keep every incomplete engineering attempt for comparison.
        archived=root/"incomplete"/str(time.time_ns())
        for j in range(n):
            if path(j).exists():
                load(path(j))
                archived.mkdir(exist_ok=True,parents=True)
                os.rename(path(j),archived/path(j).name)
    while start < n and path(start).exists():
        r = load(path(start))
        check(
            r["sig"] == sig and r["trial"] == trialkey(rows[start], load(scene_file(start))) and r["kind"] == kind,
            "invalid saved trial",
        )
        stored=load(scene_file(start))
        check(r["scene_sha256"]==digest(stored) and stored["replay"]["previous"]==previous,"changed signed input before resume")
        previous=stored["replay"]["chain"]
        if not step0:
            from metrics import check_record,check_accel
            check_record(r,r["trial"],sig,kind,rep,r["plans"][0].get("noise"))
            check_accel(r)
            check(r["route"] == route and r["rep"] == rep and type(r["success"]) is bool, "resume identity")
        start += 1
    if start == n:
        return policy
    check(not any(path(i).exists() for i in range(start + 1, n)), "gap in durable results")
    x, y = socket.socketpair()
    script = (
        'set -e; source "$OUT/src/'
        + b
        + '_env.sh"; exec "$OUT/env/'
        + b
        + '/bin/python" -u "$OUT/src/bridge.py" "$@"'
    )
    proc = subprocess.Popen(
        ["bash", "-c", script, "sim", str(y.fileno()), b, task, cond, str(n), str(start), kind],
        pass_fds=[y.fileno()],
    )
    y.close()
    link = Connection(x.detach())
    plans = []
    sent = []
    expected = None
    cursor = start
    times = []
    done = False
    try:
        while True:
            try:
                event = link.recv()
            except EOFError:
                raise RuntimeError(f"simulator exited {proc.wait()} before end of stream, see traceback above")
            if event[0] == "done":
                check(cursor == n, "short simulator stream")
                done = True
                break
            tag, i, hardware, *data = event
            check(i == cursor and i < n, "wrong ordinal")
            if expected is not None:
                check(0 < len(hardware) <= len(expected), f"empty or excess control {len(hardware)}")
                for j, (trial, cmd) in enumerate(hardware):
                    check(
                        trial == i
                        and cmd.shape == expected[j].shape
                        and cmd.dtype == expected.dtype
                        and cmd.tobytes() == expected[j].tobytes(),
                        f"native command mismatch step {len(sent)}",
                    )
                    sent.append(info(cmd))
                plans[-1]["executed"] = len(hardware)
                check(tag == "commit" or len(hardware) == len(expected), "early replan")
                expected = None
            else:
                check(not hardware, "unexpected controls")
            if tag == "commit":
                success, steps, term = data
                check(steps == len(sent) and 0 < steps <= rows[i]["limit"] and plans and term, "actual steps")
                trial = trialkey(rows[i], scene)
                value = dict(
                    sig=sig,
                    kind=kind,
                    route=route,
                    rep=rep,
                    trial=trial,
                    success=success,
                    termination=term,
                    steps=steps,
                    queries=len(plans),
                    commands=sent,
                    plans=plans,
                    planning_s=sum(times),
                    plan_seconds=times,
                    episode_s=time.perf_counter() - begin,
                    finished=now(),
                    peak_reserved_mib=torch.cuda.max_memory_reserved() >> 20,
                    peak_allocated_mib=torch.cuda.max_memory_allocated() >> 20,
                )
                seal(path(i), value)
                print(
                    "committed",
                    path(i),
                    "steps",
                    steps,
                    "queries",
                    len(plans),
                    "peak MiB",
                    value["peak_reserved_mib"],
                    flush=True,
                )
                plans = []
                sent = []
                times = []
                cursor += 1
                link.send("ack")
                continue
            check(tag == "plan", "unknown message")
            obs, text, meta = data
            raw = describe(b, obs)
            if not plans:
                check(text and meta["initial_id"] and meta["scene_seed"] is not None, "native scene identity")
                scene = dict(meta, instruction=text, initial_obs=raw, fields=describe(b, obs, True))
                if scene_file(i).exists() and digest(scene) != digest(load(scene_file(i))):
                    atomic(
                        root / "differences" / f"{cell}-{route}-{rep}-{time.time_ns()}.json",
                        dict(expected=load(scene_file(i)), observed=scene),
                    )
                check(scene['replay']['previous']==previous,'drift in accepted prefix')
                previous=scene['replay']['chain']
                seal(scene_file(i), scene)
                print("bound", task, cond, i, scene["scene_seed"], raw, flush=True)
                if policy is None:
                    p = OUT / "weights" / MODEL[b] / "LoopedWAM-E"
                    policy = StaticPolicy(b, p / "policy.pt", p / "dataset_stats.json")
                    print("strict load ok", flush=True)
                begin = time.perf_counter()
            check(meta["scene_seed"] == scene["scene_seed"] and text == scene["instruction"], "scene changed")
            if step0:
                link.send(None)
                proof = policy.step0(obs, text)
                check(proof["byte_equal"], "Step-0 failed")
                perf = {r: latency(policy, r, obs, text) for r in ROUTES}
                pending = dict(
                    sig=sig,
                    trial=trialkey(rows[i], scene),
                    kind=kind,
                    proof=proof,
                    latency=perf,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() >> 20,
                )
                cursor += 1
                continue
            torch.cuda.synchronize()
            before = time.perf_counter()
            command, m = policy.predict(route, obs, text)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - before)
            if not formal and len(plans) % 10 == 0:
                print(
                    "planning",
                    len(plans),
                    "sent",
                    len(sent),
                    "seconds",
                    round(time.perf_counter() - begin, 3),
                    flush=True,
                )
            if not plans and not formal and i==0:
                ref = load(root / "step0" / f"{cell}.json")["proof"]["paths"][route]
                check(ref["io"]["command"] == m["command"], "cold first command vs reference")
            expected = native(b, command, scene)
            entry = (
                dict(raw_sha256=raw, io=m)
                if not formal
                else dict(raw_sha256=raw, action=m["command"], noise=m["noise"]["sha256"])
            )
            plans.append(entry)
            link.send(command)
    finally:
        link.close()
        if not done and proc.poll() is None:
            proc.terminate()
        try:
            code = proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait()
    check(code == 0, f"bad simulator exit {code}")
    if step0:
        seal(path(0), pending)
    return policy

