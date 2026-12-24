"""Offline replay of R08 protocol checks, paired comparisons and Long action statistics."""
from contextlib import closing
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from scipy.stats import binomtest

from common import (
    OUT, C, LOG, COMMIT, OFFICIAL_MODEL, OFFICIAL_STATS_SHA, OFFICIAL_SHA,
    SUITES, canonical, read, digest,
)

B10, B8 = "B0_32_10_N5", "B0_32_8_N5"
E10, E20, E30 = EPOCHS = ("H8_ep10_N5", "H8_ep20_N5", "H8_ep30_N5")
N2 = "H8_best_N2"
# The extra N=5 observation is excluded from checkpoint selection.
E15 = "H8_ep15_N5"
PRIMARY = (B10, B8, *EPOCHS, N2)
CASES = (*PRIMARY, E15)
RULERS = ("Ruler1", "Ruler2")
LONG = SUITES[-1]
LIMITS = dict(zip(SUITES, (400, 400, 400, 700)))


def emit(name, text, verify):
    path = OUT / name
    if verify:
        assert path.read_bytes() == text.encode(), f"Content drift in {name}"
    else:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text)
        tmp.replace(path)


def table(name, rows, verify):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    emit(name, f.getvalue(), verify)


def behavior(actions, prefix):
    """Adjacent changes are measured after the actual execution prefix, starting at E+1."""
    x = actions[:100].astype(np.float64)
    y = x[:, :6]
    boundary = np.arange(1, len(y)) % prefix == 0
    delta = np.square(np.diff(y, axis=0))
    assert len(y) > prefix + 1
    return dict(
        observed=len(x), boundary_count=int(boundary.sum()), inside_count=int((~boundary).sum()),
        boundary_mse=float(delta[boundary].mean()), inside_mse=float(delta[~boundary].mean()),
        translation_boundary=float(delta[boundary, :3].mean()), translation_inside=float(delta[~boundary, :3].mean()),
        rotation_boundary=float(delta[boundary, 3:].mean()), rotation_inside=float(delta[~boundary, 3:].mean()),
        jerk_2nd_mse=float(np.square(np.diff(y, n=2, axis=0)).mean()),
        jerk_3rd_mse=float(np.square(np.diff(y, n=3, axis=0)).mean()),
        switches=int(np.count_nonzero(np.diff(x[:, 6]))),
    )


def average(rows):
    if not rows:
        return None
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def matches(row, **fields):
    for key, expected in fields.items():
        assert row[key] == expected, (key, row[key], expected)


def commands(conn, row, metrics):
    query = "SELECT step_id,fields FROM step_rows WHERE sid=? AND eid=? ORDER BY step_id"
    n = row["steps"]
    commands = []
    for i, (step, fields) in enumerate(conn.execute(query, (row["sid"], row["eid"]))):
        raw = json.loads(fields)
        assert i == step and raw["done"] == raw["success"] == (i + 1 == n and metrics["success"])
        commands.append(raw["action"])
    x = np.asarray(commands, dtype="<f4")
    assert x.shape == (n, 7) and np.isfinite(x).all() and np.isin(x[:, 6], [-1, 0, 1]).all()
    assert hashlib.sha256(x.tobytes()).hexdigest() == metrics["action_sha256"]
    for order, key in [(2, "jerk_2nd_mse"), (3, "jerk_3rd_mse")]:
        if n > order:
            v = np.square(np.diff(x[:, :6].astype(np.float64), n=order, axis=0)).mean()
            assert math.isclose(v, metrics[key], rel_tol=1e-12)
    return x


def store_rows(db, job, prefix):
    """Check each SQLite from metadata down to the applied 7-D command stream."""
    wal = Path(str(db) + "-wal")
    assert db.is_file() and not (wal.exists() and wal.stat().st_size), db
    uid = job["eval_id"]
    suite, task, count, limit = (job[k] for k in ("suite", "task", "count", "limit"))
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("SELECT eval_id FROM run_metadata").fetchall() == [(uid,)]
        ((run_id, metadata),) = conn.execute("SELECT eval_id,metadata FROM eval_metadata")
        assert run_id.startswith(uid + "-") and run_id.endswith(f"{suite}_task{task:02d}")
        info = json.loads(metadata)
        assert info["mode"] == "sync" and info["harness_version"].endswith(COMMIT[:9])
        cfg = info["config"]
        matches(cfg, episodes_per_task=count, max_steps=limit, mode="sync")
        matches(cfg["params"], suite=suite, task_id=task, seed=42, prefix=prefix, max_steps=limit)
        assert conn.execute("SELECT item FROM work_queue WHERE done=1 ORDER BY item").fetchall() == [(i,) for i in range(count)]
        assert conn.execute("SELECT complete FROM eval_shards").fetchall() == [(1,)]
        conn.row_factory = sqlite3.Row
        rows = list(conn.execute("SELECT * FROM episode_results ORDER BY episode_id"))
        assert len(rows) == count
        assert sum(r["steps"] for r in rows) == conn.execute("SELECT count(*) FROM step_rows").fetchone()[0]
        for i, r in enumerate(rows):
            assert r["episode_id"] == i and r["eval_id"] == run_id and not r["failure_reason"]
            m = json.loads(r["metrics"])
            matches(json.loads(r["context"]), suite=suite, task_id=task, episode_idx=i)
            assert r["status"] == ("success" if m["success"] else "fail")
            assert 0 < r["steps"] <= limit and (m["success"] or r["steps"] == limit)
            assert len(bytes.fromhex(m["initial_state_sha256"])) == 32
            yield dict(r), m, commands(conn, r, m)


def read_task(case, plan, job, batches):
    cfg = plan["config"]
    s, t = job["suite"], job["task"]
    folder = OUT / "recordings" / case / s / f"task{t:02d}"
    db = folder / f"recording-{job['eval_id']}.sqlite"
    aggregate, = folder.glob("*_aggregate.json")
    agg = read(aggregate)
    assert agg["mode"] == "sync" and agg["harness_version"].endswith(COMMIT[:9])
    task, = agg["tasks"]
    raw = sorted(task["episodes"], key=lambda a: a["episode_id"])
    result = read(OUT / "results" / case / s / f"task{t:02d}.json")
    matches(result, case=case, plan_id=plan["id"], suite=s, task_id=t, errors=0, trials=job["count"], recording=str(db))
    assert len(raw) == len(result["episodes"]) == job["count"]
    episodes = {}
    for r, m, x in store_rows(db, job, cfg["E"]):
        i, n = r["episode_id"], r["steps"]
        matches(raw[i], suite=s, task_id=t, episode_id=i, eid=r["eid"], steps=n, metrics=m)
        assert result["episodes"][i] == dict(episode=i, eid=r["eid"], steps=n, **m)
        trace = folder / "traces" / (r["eid"] + ".jsonl")
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        assert [e["physical_step"] for e in events] == list(range(0, n, cfg["E"]))
        for e in events:
            matches(e, case=case, plan_id=plan["id"], episode=i, physical=job["gpu"], slot=job["slot"],
                    inference_batch=4, K=4, N=cfg["N"], H=cfg["H"], E=cfg["E"], video_depth=30,
                    action_blocks=30 * cfg["N"], gripper_cmd=x[e["physical_step"], 6])
            assert len(bytes.fromhex(e["rgb_sha256"])) == 32
            slots = e["active_slots"]
            assert e["slot"] in slots and slots == sorted(set(slots)) and set(slots) <= set(range(4))
            key = e["physical"], e["worker"], e["batch_call"], tuple(slots)
            batches.setdefault(key, []).append(e["slot"])
        rec = dict(win=int(m["success"]), steps=n, plans=len(events), eid=r["eid"], instruction=task["task"],
                   hash=m["initial_state_sha256"], action_sha256=m["action_sha256"])
        if case in RULERS:
            rec["commands"] = x.view("<u4")
            rec["rgb"] = [e["rgb_sha256"] for e in events]
        elif s == LONG:
            rec["behavior"] = behavior(x, cfg["E"])
        episodes[s, t, i] = rec
    assert sum(e["win"] for e in episodes.values()) == result["successes"]
    return episodes, db


def collect(case, manifest, winner):
    print("Recompute", case, flush=True)
    pl = read(OUT / "plans" / f"{case}.json")
    cfg = pl["config"]
    ruler = case in RULERS
    count = 2 if ruler else 50
    suites = (LONG,) if ruler else SUITES
    baseline = case in (B10, B8) or ruler
    n, prefix = (2 if case == N2 else 5), (10 if case == B10 else 8)
    assert canonical(cfg) == pl["id"]
    matches(cfg, case=case, H=32 if baseline else 8, E=prefix, K=4, N=n, commit=COMMIT,
            seed=42, settling=30, init_states=list(range(count)), episodes=count, overlap=False, gpu_graph=False, mujoco_offsamples=0,
            amp="bf16", weights="fp32", batch=4, envs=4, stats=OFFICIAL_STATS_SHA, horizon_limits=LIMITS,
            normalization="official min/max", visual=30, action=n * 30)
    assert cfg["noise_sha256"] == {
        8: "4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394",
        32: "dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5",
    }[cfg["H"]]
    for name, h in cfg["code"].items():
        assert digest(OUT / name) == h, name
    if baseline:
        matches(cfg, weight=str(OFFICIAL_MODEL), sha256=OFFICIAL_SHA)
    else:
        source = winner if case == N2 else case
        name = f"weights/{source[:-3]}_ema.pt"
        matches(cfg, weight=str(OUT / name), sha256=manifest["files"][name]["sha256"])
    jobs = pl["jobs"]
    assert len(jobs) == 10 * len(suites)
    assert {j["gpu"] for j in jobs} == set(range(8))
    assert {(j["suite"], j["task"]) for j in jobs} == set(itertools.product(suites, range(10)))
    assignments, episodes, dbs, batches = {}, {}, set(), {}
    for j in jobs:
        s, t = j["suite"], j["task"]
        assert j["limit"] == LIMITS[s] and j["count"] == count and j["slot"] in range(4)
        assignments[s, t] = (j["gpu"], j["slot"])
        assert cfg["placement"][f"{s}/{t}"] == [j["gpu"], j["slot"]]
        assert j["eval_id"] == canonical([pl["id"], s, t])[:32]
        records, db = read_task(case, pl, j, batches)
        dbs.add(db)
        episodes.update(records)
    matches(read(C / f"slot_{case}.json"), identical=[True] * 4, shape=[4, cfg["H"], 7])
    # An interrupted worker can leave incomplete batches whose other slots are quarantined.
    partial = 0
    for key, rows in batches.items():
        assert sorted(set(rows)) == sorted(rows) and set(rows) <= set(key[-1])
        partial += len(rows) != len(key[-1])
    if partial:
        snapshots = OUT / "review/eval_interruptions" / case
        retries = sum(p.read_text(errors="replace").count("start " + case) for p in LOG.glob(f"eval_{case}_*.log"))
        assert any(snapshots.rglob("*.sqlite")) or retries > 8, case
    suites_info = {}
    for s in suites:
        per_task = [sum(episodes[s, t, i]["win"] for i in range(count)) for t in range(10)]
        suites_info[s] = dict(per_task=per_task, successes=sum(per_task), trials=count * 10)
    times = read(LOG / f"eval_{case}_times.json")
    matches(times, total=len(episodes), errors=0, counts={s: m["successes"] for s, m in suites_info.items()})
    wall = times["ended"] - times["started"]
    assert wall > 0
    plans = sum(x["plans"] for x in episodes.values())
    score = dict(suites=suites_info, successes=sum(x["win"] for x in episodes.values()), trials=len(episodes),
                 H=cfg["H"], E=prefix, N=n, plan_id=pl["id"], weight=cfg["weight"], sha256=cfg["sha256"],
                 sqlite_checked=len(dbs), started=times["started"], ended=times["ended"], wall_s=wall,
                 plans=plans, mean_plans=plans / len(episodes),
                 calls=len(batches), incomplete_calls=partial, mean_active_slots=plans / len(batches),
                 plans_per_s=plans / wall, episodes_per_min=len(episodes) * 60 / wall)
    return score, episodes, assignments, dbs


def ruler_check(a, b):
    x = read(C / "deterministic_ruler.json")
    assert a.keys() == b.keys() and len(a) == 20
    first = trajectory = init = discordant = 0
    assert len(x["pairs"]) == 20
    for key, item in zip(sorted(a), x["pairs"], strict=True):
        lhs, rhs = a[key], b[key]
        assert lhs["rgb"] == rhs["rgb"] and item["rgb_identical"]
        u, v = lhs["commands"], rhs["commands"]
        m = min(len(u), len(v))
        matches(item, task_id=key[1], init_state=key[2], wins=[bool(lhs["win"]), bool(rhs["win"])],
                hashes=[lhs["hash"], rhs["hash"]], action_hashes=[lhs["action_sha256"], rhs["action_sha256"]],
                first=np.array_equal(u[0], v[0]), trajectory=np.array_equal(u, v), lengths=[len(u), len(v)],
                compared_steps=m, equal_steps=int(np.all(u[:m] == v[:m], axis=1).sum()))
        first += int(np.array_equal(u[0], v[0]))
        trajectory += int(np.array_equal(u, v))
        init += int(lhs["hash"] == rhs["hash"])
        discordant += int(lhs["win"] != rhs["win"])
    successes = [sum(v["win"] for v in items.values()) for items in (a, b)]
    matches(x, H=32, E=8, N=5, sha256=OFFICIAL_SHA, seed=42, batch=4, suite=LONG,
            compared_steps=sum(r["compared_steps"] for r in x["pairs"]),
            bitwise_equal_steps=sum(r["equal_steps"] for r in x["pairs"]),
            total=20, status="PASS", mujoco_offsamples=0, rgb_identical=20, first_identical=first, trajectory_identical=trajectory,
            init_identical=init, success_discordant=discordant, success_difference=0, successes=successes,
            first_bitwise_rate=first / 20, trajectory_bitwise_rate=trajectory / 20)
    assert first == trajectory == init == 20 and not discordant
    return x


def pair(a, b, only_long=False):
    """Match on suite, task ID, init state and the full stabilized-state hash."""
    assert a.keys() == b.keys()
    counts = np.zeros((2, 2), dtype=np.int64)
    missing = 0
    for key, lhs in a.items():
        if only_long and key[0] != LONG:
            continue
        rhs = b[key]
        if lhs["hash"] != rhs["hash"]:
            missing += 1
            continue
        counts[lhs["win"], rhs["win"]] += 1
    (neither, l), (w, both) = counts.tolist()
    p = binomtest(w, w + l, p=0.5, alternative="two-sided").pvalue if w + l else 1.0
    return dict(paired=int(counts.sum()), unmatched=missing, W=w, L=l, net=w - l, p=float(p),
                both_win=both, both_fail=neither, A_matched=both + w, B_matched=both + l)


def comparisons(episodes, winner):
    main = [(E30, E10), (winner, B10), (winner, B8), (B8, B10), (E20, E10), (E30, E20), (N2, winner),
            (E15, E10), (E20, E15), (E30, E15), (E15, B10), (E15, B8)]
    pairs = {}
    for a, b in main + list(itertools.combinations(CASES, 2)):
        if f"{b} − {a}" in pairs or f"{a} − {b}" in pairs:
            continue
        pairs[f"{a} − {b}"] = {
            scope: pair(episodes[a], episodes[b], scope == "Long") for scope in ("all", "Long")
        }
    assert len(pairs) == math.comb(len(CASES), 2)
    return pairs


def task_tables(episodes, scores, verify, prefix=""):
    cases = tuple(scores)
    tasks, individual, behavior_rows, long_summary = [], [], [], {}
    languages = {(v["suite"], v["task"]): v["language"] for v in read(C / "task_inputs.json")["tasks"]}
    for s, t in itertools.product(SUITES, range(10)):
        instruction = episodes[cases[0]][s, t, 0]["instruction"]
        assert instruction == languages[s, t]
        task = dict(suite=s, task_id=t, instruction=instruction, trials=50)
        for case in cases:
            task[case] = scores[case]["suites"][s]["per_task"][t]
        tasks.append(task)
        for i in range(50):
            key = s, t, i
            hashes = {episodes[c][key]["hash"] for c in cases}
            row = dict(suite=s, task_id=t, init_state=i, stabilized_state_hash=next(iter(hashes)) if len(hashes) == 1 else "",
                       all_states_match=int(len(hashes) == 1))
            for case in cases:
                r = episodes[case][key]
                assert r["instruction"] == instruction
                for field in ("hash", "win", "steps", "plans", "action_sha256", "eid"):
                    row[f"{case}_{field}"] = r[field]
                if s == LONG:
                    behavior_rows.append(dict(case=case, task_id=t, init_state=i, success=r["win"], steps=r["steps"],
                                              **r["behavior"]))
            individual.append(row)
    for case in cases:
        rows = [r for k, r in episodes[case].items() if k[0] == LONG]
        assert len(rows) == 500
        long_summary[case] = dict(
            trials=len(rows), short=sum(r["steps"] < 100 for r in rows),
            first100=average([r["behavior"] for r in rows]),
            failures=average([r["behavior"] for r in rows if not r["win"]]),
            per_task=[average([episodes[case][LONG, t, i]["behavior"] for i in range(50)]) for t in range(10)],
        )
    table(prefix + "per_task_results.csv", tasks, verify)
    table(prefix + "per_episode_pairing.csv", individual, verify)
    table(prefix + "review/long_first100.csv", behavior_rows, verify)
    return tasks, long_summary


def interruption_checks(episodes):
    saved = []
    for db in sorted((OUT / "review/eval_interruptions").rglob("*.sqlite")):
        report = read(db.with_suffix(".json"))
        case, job = report["case"], report["job"]
        assert digest(db) == report["sha256"]
        assert db.name == f"recording-{job['eval_id']}.sqlite"
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
            assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            kept = []
            for ix, eid, status in conn.execute("SELECT episode_id,eid,status FROM episode_results WHERE status!='error'"):
                r = episodes[case][job["suite"], job["task"], ix]
                assert r["eid"] == eid and status == ("success" if r["win"] else "fail")
                kept.append(ix)
            assert sorted(kept) == report["kept"]
        saved.append(dict(path=str(db), case=case, preserved=len(kept), errors=len(report["errors"]),
                          orphan_steps=report["orphan_steps"]))
    return saved


def evaluate_archive(manifest, verify):
    scores, episodes, dbs, assignments = {}, {}, set(), {}
    for case in (*RULERS, *CASES):
        if case == N2:
            totals = {k: scores[k]["successes"] for k in EPOCHS}
            winner = max(reversed(EPOCHS), key=totals.get)
            matches(read(C / "winner.json"), case=winner, totals=totals,
                    successes=totals[winner], sha256=scores[winner]["sha256"])
        score, eps, assignment, paths = collect(case, manifest, winner if case == N2 else None)
        scores[case], episodes[case] = score, eps
        dbs.update(paths)
        ref = "ruler" if case in RULERS else "full"
        assert assignments.setdefault(ref, assignment) == assignment
    assert all(assignments["full"][k] == v for k, v in assignments["ruler"].items())
    assert dbs == set((OUT / "recordings").rglob("*.sqlite"))
    interrupted = interruption_checks(episodes)
    ruler = ruler_check(*(episodes.pop(k) for k in RULERS))
    calibration = {k: scores.pop(k) for k in RULERS}
    assert tuple(scores) == CASES and all(v["trials"] == 2000 for v in scores.values())
    assert winner in EPOCHS and scores[winner]["sha256"] == scores[N2]["sha256"]
    pairs = comparisons(episodes, winner)
    table("review/pair_summary.csv", [
        dict(comparison=k, subset=scope, **p) for k, row in pairs.items() for scope, p in row.items()
    ], verify)
    tasks, long_summary = task_tables(episodes, scores, verify)
    return dict(winner=winner, winner_candidates=list(EPOCHS), primary_cases=list(PRIMARY),
                supplementary_cases=[E15], scores=scores, pairs=pairs, ruler=ruler, calibration=calibration,
                long=long_summary, tasks=tasks, sqlite_checked=len(dbs), interruptions=interrupted)
