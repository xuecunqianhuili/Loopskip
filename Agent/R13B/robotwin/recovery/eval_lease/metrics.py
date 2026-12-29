"""Fail closed on drift, missing or unpaired episodes. Never aggregate a cold trial."""

from protocol import *
from report13 import difference, Drift
import numpy as np
from collections import defaultdict

BACKEND_ID = sig(backend())


def identical(a, b, label):
    delta = difference(a, b, label)
    if delta:
        raise Drift(canonical(dict(first_difference=delta)))


def check_record(r, t, sid, kind, rep, noise=None):
    require(
        (r["sig"], r["kind"], r["route"], r["rep"], r["trial"]) == (sid, kind, "C", rep, t), "trial identity"
    )
    n = len(r["plans"])
    require(
        type(r["success"]) is bool
        and r["termination"]
        and 0 < r["steps"] <= t["limit"]
        and r["queries"] == n == len(r["plan_seconds"])
        and n > 0
        and len(r["commands"]) == r["steps"] == sum(p["executed"] for p in r["plans"])
        and all(p["executed"] == E for p in r["plans"][:-1])
        and 0 < r["plans"][-1]["executed"] <= E
        and r["plans"][0]["raw_sha256"] == t["initial_obs"]
        and 0 < r["planning_s"] <= r["episode_s"]
        and sum(r["plan_seconds"]) == r["planning_s"],
        "bad episode",
    )
    if kind == "full":
        require(noise and all(p["noise"] == noise and p["action"] for p in r["plans"]), "full noise/action")
    if TWIN:
        require(
            (r["success"] and r["termination"] == "success")
            or (not r["success"] and r["termination"] == "step_limit" and r["steps"] == t["limit"]),
            "terminal",
        )
    else:
        require(r["termination"] in ("horizon", "truncated", "terminated"), "GR1 terminal")


def compare_cold(a, b, label):
    for key in ("trial", "plans", "commands", "steps", "queries", "termination", "success"):
        identical(a[key], b[key], label + "/" + key)


def check_latency(l, trial, dev, proof, model):
    require(
        l["input_sha256"] == trial["initial_obs"]
        and l["uuid"] == dev["uuid"]
        and l["B"] == 1
        and set(l["models"]) == {"E", model["candidate"]},
        "latency setup",
    )
    for k, row in l["models"].items():
        require(
            row["warmup"] == 20
            and len(row["samples_ms"]) == row["n"] >= 100
            and min(row["samples_ms"]) > 0
            and row["checkpoint_sha256"] == receipt(k, False)["checkpoint_sha256"],
            "latency sample",
        )
        for item in row["replay_ms"].values():
            require(
                {
                    "input",
                    "state_normalize",
                    "state_condition",
                    "text",
                    "vae",
                    "visual",
                    "action_0",
                    "action_1",
                    "solve_0",
                    "solve_1",
                    "postprocess",
                }
                <= item.keys(),
                "instrumentation",
            )
    identical(l["models"][model["candidate"]]["command"], proof["io"]["command"], "timed command vs Step-0")

    fast = l["accelerated"]
    ms = fast["samples_ms"]
    require(fast["backend"] == BACKEND_ID and fast["candidate"] == model["candidate"]
            and fast["n"] == len(ms) == 100 and fast["warmup"] == 20 and min(ms) > 0
            and np.isfinite(ms).all() and fast["total_launches"] == fast["total_requests"] == 121
            and fast["command"] == proof["io"]["command"], "accelerated latency proof")


def check_accel(x):
    a = x["acceleration"]
    require(a["backend"] == BACKEND_ID and a["requests"] == a["graph_replays"] == x["queries"] > 0
            and a["batch"] == 1 and a["lane"] in (0, 1), "unsigned or bypassed accelerated service")


def speed_gate(latencies, candidate):
    native = [v for l in latencies for v in l["models"][candidate]["samples_ms"]]
    accelerated = [v for l in latencies for v in l["accelerated"]["samples_ms"]]
    require(len(native) == len(accelerated) == 200 and min(native) > 0 and min(accelerated) > 0
            and np.isfinite(native).all() and np.isfinite(accelerated).all(), "missing paired timings")
    result = dict(n=len(native), native_p50_ms=float(np.median(native)),
                  accelerated_p50_ms=float(np.median(accelerated)), candidate=candidate)
    require(result["accelerated_p50_ms"] < result["native_p50_ms"],
            f"no measured B1 median improvement; full disabled {result}")
    return result


def authorize(sid, dev, primary):
    # Also checked at the child boundary. An unqualified device cannot begin a simulator.
    for hardware in [primary, dev]:
        g = L.load(gate(sid, hardware) / "gate.json")
        require(g["status"] == "PASS" and g["sig"] == sid and g["device"] == hardware
                and g["primary"] == primary and g["backend"] == BACKEND_ID, "unqualified service")
        if hardware == primary:
            speed = g["speed"]
            require(speed["n"] == 200 and 0 < speed["accelerated_p50_ms"] < speed["native_p50_ms"],
                    "speed gate not satisfied")
    require(not (root("cold", sid) / "drift.json").exists(), "unresolved drift")


def check_render(sid, dev, cell, rep, steps, ref_dev):
    path = render(sid, dev, cell, rep)
    expected = [f"{i:04d}.json" for i in range(0, steps, E)]
    require(sorted(p.name for p in path.glob("*.json")) == expected, "raw renderer audit coverage")
    frames = []
    for name in expected:
        x = L.load(path / name)
        identical(x, L.load(render(sid, ref_dev, cell, 1) / name), f"cell={cell}/render/{rep}/{name}")
        frames.append(L.digest(x))
    return L.digest(frames)


def verify_card(sid, dev, primary, write_proof=False):
    loc = gate(sid, dev)
    main = dev == primary
    reps = (1, 2) if main else (1,)
    model = L.load(plan(sid) / "manifest.json")["model"]
    require(not list((loc / "differences").glob("*.json")), "recorded scene difference")
    sample = L.load(plan(sid) / "sample.json")
    expect = {L.rowfile(loc, "C", i, j, r) for i in SAMPLES for r in reps for j in range(probe_size(i) if main else 1)}
    require(expect == set((loc / "C").glob("*.json")), "cold coverage")
    proofs, latencies = [], []
    for t in sample:
        cell = t["cell"]
        initial = L.load(plan(sid) / "selftest" / (L.logid(cell, 0) + ".json"))
        trial = L.trialkey(t, initial)
        ref = loc / "step0" / f"{cell}.json"
        row = L.load(ref)
        p = row["proof"]
        require(
            row["sig"] == sid
            and row["kind"] == "step0"
            and row["trial"] == trial
            and row["hardware"] == dev
            and p["byte_equal"]
            and set(p["paths"]) == {"C"}
            and all(p[k] == v for k, v in model.items()),
            "invalid step0",
        )
        proof = p["paths"]["C"]
        ev = proof["evidence"]
        require(
            proof["byte_equal"]
            and proof["reference"] == "official"
            and ev["prefills"] == 1
            and ev["action_blocks"] == len(ev["reads"]) == 60
            and [x[0] for x in ev["reads"]] == list(range(30)) * 2
            and all(s["loops"] == 4 and s["d"] == 0.5 for s in ev["steps"]),
            "Step-0 traversal",
        )
        acceleration = p["acceleration"]
        require(acceleration["backend"] == BACKEND_ID and acceleration["byte_equal"]
                and acceleration["launches"] == acceleration["requests"] == 1
                and acceleration["equal_tensors"] == 156, "incomplete graph trace")
        if main:
            latencies.append(row["latency"]["C"])
            check_latency(row["latency"]["C"], trial, dev, proof, model)
        else:
            identical(
                p, L.load(gate(sid, primary) / "step0" / f"{cell}.json")["proof"], f"{cell}/cross-card step0"
            )
        report = dict(cell=cell, step0_sha=sha(ref), noise=ev["noise"]["sha256"], cold=[], renderer=[])
        if not TWIN:
            report["renderer"].append(check_render(sid, dev, cell, None, 1, primary))
        source = L.load(L.rowfile(gate(sid, primary), "C", cell, 0, 1))
        for rep in reps:
            f = L.rowfile(loc, "C", cell, 0, rep)
            x = L.load(f)
            check_record(x, trial, sid, "cold", rep)
            check_accel(x)
            require(x["hardware"] == dev, "unverified cold hardware")
            if main and rep == 2:
                require(source["producer_pid"] != x["producer_pid"], "cold process reuse")
            identical(x["plans"][0]["io"]["command"], proof["io"]["command"], f"{cell}/first control")
            for a in x["plans"]:
                meta = a["io"]
                require(
                    (
                        meta["path"],
                        meta["K"],
                        meta["Kv"],
                        meta["N"],
                        meta["B"],
                        meta["E"],
                        meta["H"],
                        meta["seed"],
                        meta["prefills"],
                        meta["action_blocks"],
                    )
                    == ("C", 4, 4, 2, 1, E, 32, 42, 1, 60)
                    and meta["reads"] == ev["reads"]
                    and meta["noise"] == ev["noise"]
                    and meta["checkpoint_sha256"] == model["checkpoint_sha256"]
                    and meta["stats_sha256"] == model["stats_sha256"],
                    "wrong cold call",
                )
            compare_cold(source, x, f"{cell}/cold{rep}")
            if not TWIN:
                report["renderer"].append(check_render(sid, dev, cell, rep, x["steps"], primary))
            report["cold"].append(sha(f))
        proofs.append(report)
    require(len({p["noise"] for p in proofs}) == 1, "planning seed mismatch")
    prefix=[]
    if main:
        trials=L.load(plan(sid)/"layout.json")
        for cell in SAMPLES:
            before,after=[L.load(interrupt_file(loc,cell,resumed)) for resumed in (False,True)]
            hashes=[sha(q) for q in prefix_files(loc,cell)]
            require(before["pid"]==after["previous"]!=after["pid"] and before["sha"]==after["sha"]==hashes,
                    "interruption evidence")
            control=[]; split=[]; pairs=[]; prev=None
            for i in range(probe_size(cell)):
                t=trials[cell*L.N[B]+i]
                require((t["cell"],t["trial"])==(cell,i),"layout order")
                scene=L.load(plan(sid)/"selftest"/(L.logid(cell,i)+".json"))
                validate_scene(t,scene,prev)
                prev=scene
                trial=L.trialkey(t,scene)
                files=[L.rowfile(loc,"C",cell,i,r) for r in (1,2)]
                x,y=[L.load(q) for q in files]
                for r,rec in enumerate((x,y),1):
                    check_record(rec,trial,sid,"cold",r)
                    check_accel(rec)
                    require(rec["scene_sha256"]==L.digest(scene) and rec["hardware"]==dev,"incomplete cold record")
                compare_cold(x,y,f"{cell}/replay/{i}")
                control.append(x["producer_pid"]);split.append(y["producer_pid"])
                pairs.append(dict(key=L.logid(cell,i),scene=L.digest(scene),records=[sha(q) for q in files]))
            require(len(set(control))==1 and not set(control).intersection(split)
                    and split[-1]!=split[-2] and after["last"]==sha(files[1]),"restart boundary")
            prefix.append(dict(cell=cell,control=control,split=split,pairs=pairs,scored=False))
    if not TWIN and (A / "review/render_issue.json").exists():
        issue = L.load(A / "review/render_issue.json")
        if issue["runtime"] == sha(A / "checks/gr1_runtime.json") and issue["device"] == dev["uuid"]:
            raise Drift("same device and runtime as the unresolved native renderer issue")
    speed = speed_gate(latencies, model["candidate"]) if main else None
    result = dict(status="PASS", sig=sid, device=dev, primary=primary, scored=False, cases=proofs,
                  backend=BACKEND_ID, speed=speed, prefix=prefix)
    if write_proof:
        L.seal(loc / "gate.json", result)
    require(result == L.load(loc / "gate.json"), "gate signature")
    return result


def verified_cards(sid):
    folder = root("cold", sid)
    require(not (folder / "drift.json").exists(), "unresolved drift")
    require(
        not list(root("full", sid).glob("differences/*.json"))
        and not list(folder.glob("GPU-*/differences/*.json")),
        "unresolved recorded scene drift",
    )
    primary = L.load(folder / "primary.json")
    cards = {}
    for p in folder.glob("GPU-*/gate.json"):
        dev = L.load(p)["device"]
        require(p.parent == gate(sid, dev), "invalid card identity")
        cards[dev["uuid"]] = verify_card(sid, dev, primary)
    require(primary["uuid"] in cards, "primary gate missing")
    return cards


PAIR_FIELDS = (
    "benchmark",
    "task",
    "condition",
    "trial",
    "env_seed",
    "noise_seed",
    "limit",
    "valid_ordinal",
    "slot",
    "B",
    "scene_seed",
    "instruction",
    "initial_id",
    "initial_obs",
)


def collect(sid, external=False):
    if external:
        base = A / "plans" / B / sid
        results = A / "results" / B / sid
        cfg = L.load(base / "manifest.json")
        require(
            L.digest(cfg) == sid
            and L.digest({k: v for k, v in cfg.items() if k != "devices"}) == L.digest(L.signature(B)),
            "unmatched R13A protocol",
        )
        frozen = A / "checks" / B / sid
        require(L.load(frozen / "gate.json")["status"] == "READY", "R13A engineering gate incomplete")
        noise = L.load(frozen / "step0/0.json")["proof"]["paths"]["C"]["evidence"]["noise"]["sha256"]
    else:
        validate(sid)
        cards = verified_cards(sid)
        noise = next(iter(cards.values()))["cases"][0]["noise"]
        base = plan(sid)
        results = root("full", sid)
    rootdir = results / "C"
    rows = L.load(base / "layout.json")
    canonical_rows = full_rows()
    require(len(rows) == L.TOTAL[B], "trial count")
    expect = {L.logid(t["cell"], t["trial"]) + ".json" for t in canonical_rows}
    present = {p.name for p in rootdir.glob("*.json")}
    require(
        expect == present,
        f"incomplete full result, missing {len(expect - present)} extra {len(present - expect)}",
    )
    output = {}
    for t, canonical_row in zip(rows, canonical_rows):
        require(
            all(t[k] == v for k, v in canonical_row.items() if k not in ("worker", "device")),
            "non-native trial",
        )
        name = L.logid(t["cell"], t["trial"]) + ".json"
        path = rootdir / name
        x = L.load(path)
        scene = L.load(base / "full" / name)
        if not external:
            prev=L.load(base/"full"/(L.logid(t["cell"],t["trial"]-1)+".json")) if t["trial"] else None
            validate_scene(t,scene,prev)
            require(x["scene_sha256"]==L.digest(scene),"row does not bind scene")
        trial = L.trialkey(t, scene)
        check_record(x, trial, sid, "full", None, noise)
        if not external:
            check_accel(x)
            require(cards[x["hardware"]["uuid"]]["device"] == x["hardware"], "unqualified hardware")
        key = L.digest(dict(scene=L.digest(scene), trial={k: trial[k] for k in PAIR_FIELDS}))
        require(key not in output, "duplicate scene key")
        output[key] = dict(
            task=t["task"],
            mode=t["condition"],
            success=x["success"],
            seconds=x["episode_s"],
            planning=x["planning_s"],
            plans=x["queries"],
            steps=x["steps"],
            sha256=L.digest(x),
        )
    return output, results


def aggregate(rows):
    def means(group):
        return {
            k: sum(x[k] for x in group) / len(group) if group else None
            for k in ["seconds", "planning", "plans", "steps"]
        }

    wins = [r for r in rows if r["success"]]
    return dict(
        n=len(rows),
        successes=len(wins),
        rate=len(wins) / len(rows),
        mean=means(rows),
        mean_success=means(wins),
    )


def paired(groups):
    """Paired empirical bootstrap stratified by task. Keep each matched pair intact."""
    from scipy.stats import binomtest

    rng = np.random.default_rng(42)
    bootstrap = np.zeros(20000, dtype=np.int64)
    w = l = n = 0
    for pairs in groups:
        delta = np.array(pairs, dtype=np.int64)
        wp = int((delta == 1).sum())
        lp = int((delta == -1).sum())
        count = len(delta)
        draws = rng.multinomial(
            count, [wp / count, lp / count, (count - wp - lp) / count], size=len(bootstrap)
        )
        bootstrap += draws[:, 0] - draws[:, 1]
        w += wp
        l += lp
        n += count
    return dict(
        n=n,
        W=w,
        L=l,
        net=w - l,
        delta=(w - l) / n,
        exact_mcnemar_two_sided_p=float(binomtest(w, w + l, 0.5, alternative="two-sided").pvalue)
        if w + l
        else 1.0,
        within_task_paired_bootstrap_95=np.percentile(bootstrap / n, [2.5, 97.5]).tolist(),
    )


def summarize(rows, baseline=None):
    if baseline is not None:
        require(rows.keys() == baseline.keys(), "mismatched paired keys")
    per_mode = defaultdict(lambda: defaultdict(list))
    for key, row in rows.items():
        per_mode[row["mode"]][row["task"]].append(key)

    def data(keys):
        return aggregate([rows[k] for k in keys])

    modes = {}
    for mode, tasks in per_mode.items():
        out = data([k for keys in tasks.values() for k in keys])
        out["tasks"] = {name: data(keys) for name, keys in tasks.items()}
        if baseline is not None:
            deltas = []
            for task, keys in tasks.items():
                d = [int(rows[k]["success"]) - int(baseline[k]["success"]) for k in keys]
                out["tasks"][task]["paired"] = paired([d])
                deltas.append(d)
            out["paired"] = paired(deltas)
        modes[mode] = out
    return modes


def timing(sid):
    folder = root("cold", sid)
    dev = L.load(folder / "primary.json")
    records = {}
    for cell in SAMPLES:
        source = gate(sid, dev) / "step0" / f"{cell}.json"
        x = L.load(source)
        records[str(cell)] = dict(trial=x["trial"], source=str(source), **x["latency"]["C"])
    combined = {}
    for model in next(iter(records.values()))["models"]:
        values = [v for row in records.values() for v in row["models"][model]["samples_ms"]]
        combined[model] = dict(
            n=len(values),
            mean_ms=float(np.mean(values)),
            p50_ms=float(np.percentile(values, 50)),
            p95_ms=float(np.percentile(values, 95)),
        )
    ms = [v for row in records.values() for v in row["accelerated"]["samples_ms"]]
    combined["accelerated"] = dict(n=len(ms), mean_ms=float(np.mean(ms)), p50_ms=float(np.median(ms)),
                                   p95_ms=float(np.percentile(ms, 95)))
    output = dict(
        primary=dev,
        backend=backend(),
        combined=combined,
        per_case=records,
        scored=False,
        method="official and accelerated B1, identical observations, cached prompt, E first, then F alternating native and accelerated, synchronized end-to-end",
        replay="independent synchronized reconstruction, verified against native command bytes",
    )
    L.seal(folder / "timing.json", output)
    return dict(summary=combined, source=str(folder / "timing.json"))


def report(sid):
    rows, results = collect(sid)
    manifest = L.load(plan(sid) / "manifest.json")
    compare_to = None
    baseline = None
    excluded = []
    if manifest["model"]["candidate"] == "F":
        # Never choose by outcome. Inspect complete signed native runs in fixed priority order.
        for directory, external in ((A / "results" / B, True), (D / "results", False)):
            if baseline is not None:
                break
            for path in sorted(directory.glob("*/C")):
                other = path.parent.name
                if other == sid:
                    continue
                try:
                    if not external:
                        require(validate(other, False)["model"]["candidate"] == "E", "not E")
                    values, _ = collect(other, external)
                    require(rows.keys() == values.keys(), "different paired episode keys")
                    baseline = values
                    compare_to = dict(root=str(path), sig=other, records_digest=sig(values))
                    break
                except (KeyError, ValueError, FileNotFoundError) as e:
                    excluded.append(dict(path=str(path), reason=str(e)))
    result = dict(
        status="COMPLETE",
        sig=sid,
        records_digest=sig(rows),
        model=manifest["model"],
        acceleration=backend(),
        latency=timing(sid),
        n=len(rows),
        per_condition=summarize(rows, baseline),
        compared_with=compare_to,
        missing_baseline=(baseline is None and manifest["model"]["candidate"] == "F"),
        excluded=excluded,
        paired_interval="95% percentile bootstrap, resample whole pairs within each task, 20000 draws, seed 42",
    )
    L.seal(
        results / ("paired.json" if compare_to else "absolute.json"),
        {k: v for k, v in result.items() if k != "excluded"},
    )
    write(results / "report.json", result)
    return result
