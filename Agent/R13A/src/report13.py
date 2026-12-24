"""Strict evidence and paired full results. Cold results are never aggregated for scoring."""

from ledger import *
import statistics, math


class Drift(ValueError):
    pass


def difference(a, b, key=""):
    if type(a) != type(b):
        return (key, type(a).__name__, type(b).__name__)
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return (key, sorted(a), sorted(b))
        order = ["raw_sha256", "io", "raw", "instruction", "image", "state", "noise", "reads", "chunk", "command"]
        for k in sorted(a, key=lambda k: order.index(k) if k in order else len(order)):
            d = difference(a[k], b[k], key + "/" + k)
            if d:
                return d
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b)):
            d = difference(x, y, key + "/" + str(i))
            if d:
                return d
        if len(a) != len(b):
            return (key, len(a), len(b))
    elif a != b:
        return (key, a, b)


def compare(root, route, cell):
    a, b = [load(rowfile(root, route, cell, 0, r)) for r in (1, 2)]
    ref = load(root / "step0" / f"{cell}.json")
    for i, r in enumerate([a, b], 1):
        check((r["kind"], r["sig"], r["route"], r["rep"]) == ("cold", root.name, route, i), "wrong cold identity")
        check(
            r["trial"] == ref["trial"]
            and r["steps"] == len(r["commands"]) == sum(x["executed"] for x in r["plans"])
            and r["steps"] > 0,
            "step record",
        )
        check(len(r["plans"]) == r["queries"] == len(r["plan_seconds"]), "invalid plan count")
        check(
            r["plans"][0]["io"]["command"] == ref["proof"]["paths"][route]["io"]["command"], "Step-0 prefix drift"
        )
        for p in r["plans"]:
            m = p["io"]
            check(
                m["path"] == route
                and m["B"] == 1
                and m["seed"] == 42
                and m["prefills"] == 1
                and m["noise"] == ref["proof"]["paths"][route]["evidence"]["noise"],
                "plan metadata",
            )
            check(
                m["action_blocks"] == dict(C=60, A=36, B=30, S=150)[route]
                and len(m["reads"]) == m["action_blocks"],
                "slot count",
            )
    for key in ["trial", "plans", "commands", "queries", "steps", "termination", "success"]:
        d = difference(a[key], b[key], key)
        if d:
            delta = dict(bench=a["trial"]["benchmark"], cell=cell, path=route, first=d)
            seal(root / "differences" / f"{cell}-{route}.json", delta)
            raise Drift(str(delta))
    return dict(
        cell=cell,
        route=route,
        queries=a["queries"],
        steps=a["steps"],
        equal=True,
        cold_sha256=[sha(rowfile(root, route, cell, 0, r)) for r in (1, 2)],
    )


def render_gate(root):
    differences = []
    for cell in sample("gr1"):
        ref = load(root / "render" / f"{cell}-all-None" / "0000.json")
        for route in ROUTES:
            q1, q2 = [load(rowfile(root, route, cell, 0, j)) for j in (1, 2)]
            views = []
            for rep, rec in enumerate((q1, q2), 1):
                frames = sorted((root / "render" / f"{cell}-{route}-{rep}").glob("*.json"))
                check(len(frames) == rec["queries"], "missing raw image")
                view = [load(x) for x in frames]
                for frame, request in zip(view, rec["plans"]):
                    check(
                        frame["frame"]["latest_rgb"]["sha256"] == request["io"]["raw"]["video.ego_view"]["sha256"],
                        "raw crop vs payload",
                    )
                views.append(view)
                d = difference(ref, view[0])
                if d:
                    differences.append([cell, route, rep, "Step-0", d])
            d = difference(*views)
            if d:
                differences.append([cell, route, "cold pair", "raw", d])
    seal(root / "render_gate.json", dict(differences=differences, equal=not differences))
    if differences:
        raise Drift(f"raw render drift {differences[0]}")
    # An unresolved native redraw failure also blocks promotion if a finite sample happens to match.
    if (OUT / "review/render_issue.json").is_file():
        issue = load(OUT / "review/render_issue.json")
        if (
            issue["runtime"] == sha(OUT / "checks/gr1_runtime.json")
            and issue["device"] == load(root / "step0/1.json")["trial"]["device"]["uuid"]
        ):
            raise Drift("same native renderer has reproducible raw pixel drift, see review/render_issue.json")


def gate(b, sig, write=False):
    root = runroot(b, sig, "cold")
    base = OUT / "plans" / b / sig
    check(digest(load(base / "manifest.json")) == sig, "wrong signed run")
    samples = load(base / "sample.json")
    check(
        [r["cell"] for r in samples] == sample(b) and len({r["device"]["uuid"] for r in samples}) == 1,
        "sample grouping",
    )
    pairs = []
    for t in samples:
        cell = t["cell"]
        ref = load(root / "step0" / f"{cell}.json")
        check(
            ref["trial"] == trialkey(t, load(base / "selftest" / (logid(cell, 0) + ".json"))),
            "wrong initial state",
        )
        p = ref["proof"]
        check(
            ref["sig"] == sig
            and p["byte_equal"]
            and p["empty_deletion_A"]
            and all(p["paths"][r]["byte_equal"] for r in ROUTES),
            "Step-0",
        )
        check(set(ref["latency"]) == set(ROUTES), "missing latency")
        for r in ROUTES:
            pairs.append(compare(root, r, cell))
    exp = {rowfile(root, r, c, 0, rep) for r in ROUTES for c in sample(b) for rep in (1, 2)}
    present = {f for r in ROUTES for f in (root / r).glob("*.json")}
    check(exp == present and len(present) == 16, "missing or duplicate cold records")
    before, after = [load(root / name) for name in ("interrupted.json", "resumed.json")]
    check(
        before["hash"] == after["hash"] == sha(rowfile(root, "C", sample(b)[0], 0, 1))
        and before["pid"] != after["pid"]
        and before["sig"] == after["sig"] == sig,
        "recovery evidence",
    )
    if b == "gr1":
        render_gate(root)
    if list((root / "differences").glob("*.json")):
        raise Drift("unresolved differences")
    result = dict(
        benchmark=b, sig=sig, batch=1, device=samples[0]["device"], cold_pairs=pairs, scored=False, status="READY"
    )
    if write:
        seal(root / "gate.json", result)
    check(result == load(root / "gate.json"), "gate mismatch")
    return result


def metrics(rows):
    mean = statistics.mean
    wins = [x["episode_s"] for x in rows if x["success"]]
    return dict(
        episodes=len(rows),
        rate=len(wins) / len(rows),
        mean_episode_s=mean(x["episode_s"] for x in rows),
        mean_success_s=mean(wins) if wins else None,
        mean_planning_s=mean(x["planning_s"] for x in rows),
        mean_queries=mean(x["queries"] for x in rows),
        mean_steps=mean(x["steps"] for x in rows),
    )


def paired(a, b):
    check(a.keys() == b.keys() and a, "missing or extra paired trials")
    w = sum(a[k]["success"] and not b[k]["success"] for k in a)
    l = sum(b[k]["success"] and not a[k]["success"] for k in a)
    n = w + l
    from scipy.stats import binomtest

    return dict(pairs=len(a), wins=w, losses=l, net=w - l, p_two_sided=binomtest(w, n, 0.5).pvalue if n else 1.0)


def report(b, sig):
    root = runroot(b, sig, "full")
    plan = load(OUT / "plans" / b / sig / "layout.json")
    data = {}
    for r in ROUTES:
        if (root / r).is_dir():
            data[r] = result_keys(b, root, plan, r)
    check(data, "no full results")
    result = {}
    for cond in sorted({s for _, s in cells(b)}):
        subset = {r: {k: x for k, x in v.items() if x["trial"]["condition"] == cond} for r, v in data.items()}
        taskscores = {
            r: {t: metrics([x for x in v.values() if x["trial"]["task"] == t]) for t in tasks(b)}
            for r, v in subset.items()
        }
        pairs = {
            a + "-" + c: paired(subset[a], subset[c]) for a, c in ["CA", "BA", "SC"] if a in data and c in data
        }
        result[cond] = dict(
            by_task=taskscores,
            overall={r: metrics(list(v.values())) for r, v in subset.items()},
            comparisons=pairs,
        )
    seal(root / ("report-" + "".join(data) + ".json"), result)
    return result
