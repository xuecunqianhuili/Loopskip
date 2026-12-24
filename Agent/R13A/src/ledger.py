"""Fixed trial indices. Bind actual accepted scenes before a policy sees the first frame."""

from pathlib import Path
from resources import OUT, atomic, now
from inspect13 import MODEL, OFF
from fetch import sha, EXPECTED, REV
import hashlib, json, runpy, yaml, os, subprocess

ROUTES = "CABS"
N = {"gr1": 50, "twin": 100}
TOTAL = {"gr1": 1200, "twin": 10000}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def load(p):
    record = json.loads(p.read_text())
    data = record["data"]
    check(digest(data) == record["sha256"], f"bad record {p}")
    return data


def seal(p, data):
    if p.exists():
        check(digest(load(p)) == digest(data), f"changed signed input {p}")
    else:
        atomic(p, dict(sha256=digest(data), data=data))


def tasks(b):
    if b == "gr1":
        gr = runpy.run_path(str(OFF / "src/loopedwam/data/robocasa_gr1.py"))
        return {k: 720 for k in gr["GR1_ENV_NAMES"]}
    limits = yaml.safe_load((OUT / "review/r13_steps.yml").read_text())
    upstream = OUT / "vendor/twin/RoboTwin/task_config/_eval_step_limit.yml"
    if upstream.exists():
        check(limits == yaml.safe_load(upstream.read_text()), "RoboTwin step limits")
    return limits


def cells(b):
    return [
        (task, cond) for task in tasks(b) for cond in (["tabletop"] if b == "gr1" else ["clean", "randomized"])
    ]


def sample(b):
    a = cells(b)
    return [0, 1 if b == "gr1" else 3]


def layout(b, devs):
    limits = tasks(b)
    rows = []
    for cell, (task, cond) in enumerate(cells(b)):
        for trial in range(N[b]):
            w = cell % len(devs)
            rows.append(
                dict(
                    benchmark=b,
                    task=task,
                    condition=cond,
                    cell=cell,
                    trial=trial,
                    env_seed=0 if b == "gr1" else 42,
                    noise_seed=42,
                    limit=limits[task],
                    valid_ordinal=trial,
                    worker=w,
                    slot=0,
                    B=1,
                    device=devs[w],
                )
            )
    check(len(rows) == TOTAL[b], "wrong plan size")
    return rows


def signature(b):
    files = [
        OUT / "src" / p
        for p in [
            "policy13.py",
            "policy_audit.py",
            "bridge.py",
            "worker.py",
            "ledger.py",
            "base.sh",
            f"{b}_env.sh",
            f"{b}_sim.py",
        ]
    ]
    import importlib.metadata as metadata

    versions = {k: metadata.version(k) for k in ["torch", "numpy", "Pillow", "transformers", "einops"]}
    config = OUT / "checks" / f"{b}_runtime.json"
    if config.exists():
        files.append(config)
    if b == "twin":
        files.append(OUT / "src/twin_render.py")
    return dict(
        bench=b,
        batch=1,
        versions=versions,
        t5=os.getenv("R13_NATIVE_T5", "0"),
        weights={k: h for k, h in EXPECTED.items() if k.startswith(MODEL[b] + "/")},
        wan=sha(OUT / "review/wan.sha256"),
        revision=REV,
        official="51aac2536c4857275a66f0229ad02a1351a5c341",
        src={str(f.relative_to(OUT)): sha(f) for f in files},
        cells=cells(b),
        limits=tasks(b),
    )


def logid(cell, i):
    return f"{cell:03d}-{i:03d}"


def runroot(b, sig, kind):
    return OUT / ("checks" if kind != "full" else "results") / b / sig


def rowfile(root, route, cell, i, rep=None):
    return root / route / (logid(cell, i) + ("" if rep is None else f"-cold{rep}") + ".json")


def trialkey(row, scene):
    return dict(
        row,
        scene_seed=scene["scene_seed"],
        instruction=scene["instruction"],
        initial_id=scene["initial_id"],
        initial_obs=scene["initial_obs"],
    )


def result_keys(b, root, plan, route, partial=False):
    p = root / route
    exp = {logid(t["cell"], t["trial"]) for t in plan}
    on_disk = {f.stem for f in p.glob("*.json")}
    check(
        (exp >= on_disk if partial else exp == on_disk) and len(exp) == TOTAL[b],
        f"{route} missing={len(exp - on_disk)} extra={len(on_disk - exp)}",
    )
    rows = {}
    for t in plan:
        sid = logid(t["cell"], t["trial"])
        if partial and sid not in on_disk:
            continue
        r = load(p / (sid + ".json"))
        scene = load(OUT / "plans" / b / root.name / "full" / (sid + ".json"))
        key = trialkey(t, scene)
        check(
            r["trial"] == key and r["sig"] == root.name and r["route"] == route and r["kind"] == "full",
            f"key mismatch {sid}",
        )
        check(
            type(r["success"]) is bool
            and 0 < r["steps"] <= t["limit"]
            and r["queries"] == len(r["plans"]) > 0
            and r["steps"] == len(r["commands"]) == sum(q["executed"] for q in r["plans"])
            and r["termination"],
            "incomplete episode",
        )
        k = digest(key)
        check(k not in rows, "duplicate paired key")
        rows[k] = r
    return rows


if __name__ == "__main__":
    dev = json.loads((OUT / "checks/devices.json").read_text())
    for b in MODEL:
        rows = layout(b, dev)
        file = OUT / "plans" / f"{b}-B1-{digest(rows)[:16]}.json"
        seal(file, rows)
        print(file, len(rows), [(cells(b)[i], tasks(b)[cells(b)[i][0]]) for i in sample(b)])
