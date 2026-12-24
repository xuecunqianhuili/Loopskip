"""Check SQLite against episode JSON before aggregating. The policy never receives analysis data."""

import math
from collections import Counter
import csv
import contextlib
import hashlib
import json
import sqlite3
import numpy as np
from common import ROOT, R05, OUT, eval_labels, SUITES, save, read
from evaluate import rows, result_path, finish, directory, db_path

CONTROL = "R05 C"
HISTORIES = {
    "LoopedWAM-E K4 N2": ROOT / "results/libero/baselines/loopedwam_e_ka4_n2",
    "R04 E1": ROOT / "Agent/R04/results/E1",
    "R04 E3": ROOT / "Agent/R04/results/E3",
    "R05 B": R05 / "results/B",
    CONTROL: R05 / "results/C",
}


def action_stats(path, eid, n, sha):
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        vals = [
            json.loads(s)["action"]
            for (s,) in db.execute("select fields from step_rows where eid=? order by step_id", (eid,))
        ]
    x = np.array(vals, dtype="<f4")
    assert x.shape == (n, 7) and np.isfinite(x).all()
    assert hashlib.sha256(x.tobytes()).hexdigest() == sha
    p = x[:, :6].astype("float64")
    return dict(
        steps=n,
        translation_l2=float(np.linalg.norm(p[:, :3], axis=-1).mean()),
        rotation_l2=float(np.linalg.norm(p[:, 3:], axis=-1).mean()),
        second_diff_mse=float((np.diff(p, n=2, axis=0) ** 2).mean()),
        switches=int((np.diff(x[:, 6]) != 0).sum()),
    )


def collect(label):
    historic = label in HISTORIES
    root = HISTORIES.get(label, OUT / "results" / label)
    pl = None if historic else read(OUT / f"plans/{label}.json")
    result, episodes, fails = {}, {}, {}
    calls = Counter()
    sqlite_count = 0
    for s in SUITES:
        counts = []
        for i in range(10):
            if label.startswith("Looped"):
                path = root / s / f"task{i}.json"
                db = None
            elif historic:
                path = root / s / f"task{i:02d}.json"
                (db,) = (root.parents[1] / "recordings" / root.name / s / f"task{i:02d}").glob(
                    "recording-*.sqlite"
                )
            else:
                (job,) = [j for j in pl["jobs"] if j["suite"] == s and j["task"] == i]
                finish(label, job, pl["id"])
                path = result_path(label, job)
                db = db_path(label, job)
            obj = read(path)
            assert obj["suite"] == s and obj.get("task_id", obj.get("task")) == i
            assert [x["episode"] for x in obj["episodes"]] == list(range(50))
            wins = sum(x["success"] for x in obj["episodes"])
            assert wins == obj["successes"]
            counts.append(wins)
            if db is None:
                continue
            recorded, err = rows(db)
            assert len(recorded) == 50
            sqlite_count += 1
            for j, ep in enumerate(obj["episodes"]):
                r = recorded[j]
                fields = json.loads(r["metrics"])
                h = fields["initial_state_sha256"]
                assert (
                    ep["success"] == fields["success"]
                    and r["steps"] == ep["steps"]
                    and ep["initial_state_sha256"] == h
                )
                episodes[s, i, j] = dict(hash=h, win=int(ep["success"]), steps=ep["steps"])
                if s == SUITES[-1] and not ep["success"] and (not historic or label == CONTROL):
                    fails[i, j] = action_stats(db, r["eid"], r["steps"], fields["action_sha256"])
                if not historic:
                    trace = directory(label, job) / "traces" / (r["eid"] + ".jsonl")
                    for event in trace.read_text().splitlines():
                        e = json.loads(event)
                        calls[e["physical"], e["worker"], e["batch_call"]] += 1
        result[s] = dict(successes=sum(counts), trials=500, per_task=counts)
    total = sum(v["successes"] for v in result.values())
    summary = dict(
        suites=result,
        successes=total,
        trials=2000,
        sqlite_checked=sqlite_count,
        fails_long=[dict(task=i, init=j, **v) for (i, j), v in fails.items()],
        hashes=len(episodes),
    )
    if historic:
        other = read(root / "summary.json")
        assert all(
            other["suites"][s]["successes"] == result[s]["successes"] and other["suites"][s]["trials"] == 500
            for s in SUITES
        )
    else:
        span = read(OUT / f"logs/eval_{label}_times.json")
        elapsed = span["ended"] - span["started"]
        assert len(episodes) == 2000 and max(calls.values()) <= 4 and elapsed > 0
        summary.update(
            config=pl["config"],
            wall_s=elapsed,
            episodes_s=2000 / elapsed,
            requests_s=sum(calls.values()) / elapsed,
            mean_batch=sum(calls.values()) / len(calls),
            batch_histogram=dict(Counter(calls.values())),
        )
        path = root / "summary.json"
        if path.exists():
            assert read(path) == json.loads(json.dumps(summary))
        else:
            save(path, summary)
    return summary, episodes


def pair(a, b, long_only=False):
    w = l = both = neither = miss = sa = sb = 0
    for k in a.keys() | b.keys():
        if long_only and k[0] != SUITES[-1]:
            continue
        if k not in a or k not in b or a[k]["hash"] != b[k]["hash"]:
            miss += 1
            continue
        x, y = a[k]["win"], b[k]["win"]
        w += int(x > y)
        l += int(x < y)
        both += int(x == y == 1)
        neither += int(x == y == 0)
        sa += x
        sb += y
    assert sa == sb + w - l and sa == both + w and sb == both + l
    n = w + l
    p = min(1.0, (2 * sum(math.comb(n, i) for i in range(min(w, l) + 1))) / (1 << n))
    return dict(
        W=w,
        L=l,
        both_win=both,
        both_fail=neither,
        unmatched=miss,
        paired=sa + neither + l,
        succ_A_matched=sa,
        succ_B_matched=sb,
        p_exact=p if sa + neither + l else None,
    )


def write_table(path, records):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def history():
    summaries = {}
    for label in HISTORIES:
        summaries[label], episodes = collect(label)
        if label == CONTROL:
            assert len(episodes) == 2000
            assert sum(e["win"] for e in episodes.values()) == summaries[label]["successes"]
            same = pair(episodes, episodes)
            assert same["W"] == same["L"] == same["unmatched"] == 0 and same["p_exact"] == 1.0
        print(label, summaries[label]["successes"], len(episodes), flush=True)
    save(OUT / "checks/history.json", summaries)


def long_report(selected):
    titles = list(selected)
    names = {
        r["task"]: r["language"]
        for r in read(OUT / "checks/task_inputs.json")["tasks"]
        if r["suite"] == SUITES[-1]
    }
    lines = [
        "# LIBERO-Long 逐任务诊断",
        "",
        "每列分母为 50，表内为成功率。B0_N5 使用本地官方 LoopedWAM-E 权重和原始归一化，R05 C 仅作跨代参考。",
        "",
        "|任务|" + "|".join(titles) + "|",
        "|---|" + "---:|" * len(titles),
    ]
    for i in range(10):
        lines.append(
            f"|{i} · {names[i]}|"
            + "|".join(f"{obj['suites'][SUITES[3]]['per_task'][i] * 2}%" for obj in selected.values())
            + "|"
        )
    lines.extend(
        [
            "",
            "失败局按局等权。幅值为平移与旋转三维指令的逐步 L2 均值，抖动为连续六维二阶差分均方。夹爪切换按环境命令变化计次。仅使用公开结束信号及实际执行的动作，无法仅凭这些量确定失败原因。",
            "",
            "|配置|失败局|步数分布|平移幅值|旋转幅值|抖动|夹爪切换均数|",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for title, obj in selected.items():
        fails = obj["fails_long"]
        assert len(fails) == 500 - obj["suites"][SUITES[3]]["successes"]
        hist = "、".join(f"{k} 步 {v} 局" for k, v in sorted(Counter(x["steps"] for x in fails).items()))
        cells = [
            f"{np.mean([x[k] for x in fails]):.6g}" if fails else "—"
            for k in ("translation_l2", "rotation_l2", "second_diff_mse", "switches")
        ]
        lines.append(f"|{title}|{len(fails)}|{hist}|" + "|".join(cells) + "|")
    lines.extend(
        [
            "",
            "## 失败清单",
            "",
            "|配置|任务|初态|步数|平移幅值|旋转幅值|抖动|夹爪切换|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for title, obj in selected.items():
        for row in obj["fails_long"]:
            lines.append(
                f"|{title}|{row['task']}|{row['init']}|{row['steps']}|{row['translation_l2']:.5g}|{row['rotation_l2']:.5g}|{row['second_diff_mse']:.5g}|{row['switches']}|"
            )
    (OUT / "failure_analysis_long.md").write_text("\n".join(lines) + "\n")


def final():
    scores = {}
    eps = {}
    for name in (*eval_labels(), CONTROL):
        scores[name], eps[name] = collect(name)
    pairs = {}
    comparisons = [("E1b", "B0_N5"), ("E1b", "E1a"), ("E1b", "E1d"), ("E1c", "E1a"), ("E1b", CONTROL)]
    if "E1d_N6" in scores:
        comparisons.append(("E1b", "E1d_N6"))
    for a, b in comparisons:
        pairs[f"{a} vs {b}"] = dict(overall=pair(eps[a], eps[b]), long=pair(eps[a], eps[b], True))
    tasks = []
    table = []
    for s in SUITES:
        for i in range(10):
            tasks.append(
                dict(suite=s, task_id=i, **{k: v["suites"][s]["per_task"][i] for k, v in scores.items()})
            )
            for j in range(50):
                key = s, i, j
                row = dict(suite=s, task_id=i, init_state=j, stabilized_state_hash=eps["E1b"][key]["hash"])
                for label, d in eps.items():
                    entry = d[key]
                    row.update({label + "_" + k: v for k, v in entry.items()})
                    row[label + "_paired_E1b"] = int(row["stabilized_state_hash"] == entry["hash"])
                table.append(row)
    assert len(tasks) == 40 and len(table) == 2000
    for k, d in scores.items():
        assert d["successes"] == sum(row[k] for row in tasks) == sum(row[k + "_win"] for row in table)
    write_table(OUT / "per_task_results.csv", tasks)
    write_table(OUT / "per_episode_pairing.csv", table)
    long_report(scores)
    save(OUT / "checks/evaluation.json", dict(scores=scores, pairs=pairs))


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["history"]:
        history()
    elif sys.argv[1:] == ["final"]:
        final()
    else:
        raise SystemExit("choose history or final")
