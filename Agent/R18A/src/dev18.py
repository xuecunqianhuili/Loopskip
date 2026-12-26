"""Read-only R17 dev fork reconstruction. Never imports the inference or simulation stack."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import struct
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ARCHIVE = Path("/home/jmguo/code/LooSkip/Agent/R17")
ROUTER = "2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77"
NOISE = "4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394"
PATHS = [()] + list(itertools.combinations(range(1, 7), 3))
MASKS = ["P42"] + ["".join(map(str, p)) for p in PATHS[1:]]
EVENTS = ["close", "open", "hold_close", "hold_open", "multi", "unknown"]
MATCH = ["slot", "step", "remaining", "state", "input_sha256", "rgb_sha256",
         "proprio_sha256", "cameras", "noise_sha256"]


def check(ok, *context):
    if not ok:
        raise ValueError(context)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sign(x):
    return sha(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode())


def unique(rows, fields):
    out = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        key = key[0] if len(key) == 1 else key
        check(key not in out, "duplicate", fields, key)
        out[key] = row
    return out


def same(row, **want):
    for key, val in want.items():
        check(str(row[key]) == str(val), row.get("root_key"), key, row[key], val)


def context(commands, step):
    """Only actual pre-anchor commands. A change at t is observable before the plan at t+1."""
    g = [int(x[6]) for x in commands[:step]]
    check(len(g) == step and step % 8 == 0, "prefix length", step)
    changes = [i for i in range(1, step) if g[i-1] * g[i] == -1]
    prev = [i for i in changes if i >= step-8]
    direction = lambda i: "close" if g[i] == 1 else "open"
    if not g or 0 in g[-9:]:
        kind = "unknown"
    elif len(prev) > 1:
        kind = "multi"
    elif prev:
        kind = direction(prev[0])
    else:
        kind = "hold_" + direction(-1)
    return dict(prev_event=kind, prev_block_start=(step-8 if step else None),
                prev_changes=(len(prev) if kind != "unknown" else None),
                last_event=(direction(changes[-1]) if changes else "none"),
                last_event_step=(changes[-1] if changes else None),
                last_event_age=(step-changes[-1] if changes else None),
                previous_command=(g[-1] if g else None))


def route(i):
    a = [b+2 for b in PATHS[i]]
    return [list(range(3))+a+list(range(21, 30)), [b for b in range(30) if b not in a]]


SLOTS = [route(i) for i in range(21)]


def validate(row, root, branch, idx, path):
    """Use actual terminal records. Validate the whole suffix and the earlier commands."""
    rk, limit, slot = root["root_key"], root["limit"], root["slot"]
    start, first = branch["step"], branch["id"]
    end = row["steps"]
    same(row, root_key=rk, slot=slot, start=start)
    check(type(row["success"]) is bool and 0 <= start < end <= limit, rk, "termination state")
    check(row["success"] or end == limit, rk, "premature failure")
    same(row, terminal=("success" if row["success"] else "timeout"))
    plans, cmd = row["plans"], row["commands"]
    check(len(plans) == (end-start+7)//8 and len(cmd) == end-start, rk, "steps")
    for i, p in enumerate(plans):
        t, pid = start+8*i, first if i == 0 else 0
        check((p["id"], p["slot"], p["step"], p["remaining"]) == (pid, slot, t, limit-t),
              rk, path, t, "schedule")
        check(p["steps_slots"] == SLOTS[pid] and p["noise_sha256"] == NOISE, rk, path, t)
        action = p["action"]
        check(len(action) == 8 and all(len(v) == 7 and v[-1] in (-1, 0, 1) and
              all(map(math.isfinite, v)) for v in action), rk, t, "command")
        check(sha(struct.pack("<56f", *itertools.chain.from_iterable(action))) == p["action_sha256"],
              rk, t, "command digest")
        check(cmd[i*8:i*8+8] == action[:min(8, end-t)], rk, t, "executed command")
    same(idx, root_key=rk, split="dev", slot=slot, wave=branch["wave"], j=branch["j"],
         key=branch["key"], kind=branch["kind"], suite=root["suite"], task_id=root["task_id"],
         start=start, steps=end, terminal=row["terminal"], success=int(row["success"]),
         suffix_steps=end-start, remaining=limit-start, requests=len(plans), first_id=first,
         first_action=plans[0]["action_sha256"], source=path)


class Archive:
    def __init__(self):
        done = (ARCHIVE / "DONE").read_bytes()
        self.hashes = {"DONE": sha(done)}
        entries = [line.split("  ", 1) for line in done.decode().splitlines()]
        self.receipt = {path: digest for digest, path in entries}
        check(len(entries) == len(self.receipt), "duplicate entry in DONE")
        self.headers = {}
        self.sources = dict(root=str(ARCHIVE), sha256=self.hashes, headers=self.headers)
        self.read("weights/router.pt")
        self.deployment = self.obj("plans/deployment.json")
        dis = self.obj("checks/disjoint.json")
        col = self.obj("checks/collection.json")
        lab = self.obj("checks/labels.json")
        acc = self.obj("checks/acceptance.json")
        moth = self.obj("checks/mothers.json")
        forks = self.obj("checks/branches.json")
        run = self.obj("plans/run.json")
        for x in [dis, col, lab, acc, moth, forks]:
            check(x["status"] == "PASS", "non-PASS archival check")
        for x in [dis, lab, self.deployment]:
            check(sign({k: v for k, v in x.items() if k not in ("signature", "router_sha256")})
                  == x["signature"], "signature", x["signature"])
        self.cs = col["signature"]
        self.raw = lab["raw"]
        check(sign(run["spec"]) == run["signature"] == acc["signature"], "run signature")
        check(sign(col["spec"]) == self.cs == lab["collection_signature"] == moth["signature"]
              == forks["signature"], "collection signature")
        check(ROUTER == self.hashes["weights/router.pt"] == self.deployment["router_sha256"]
              == acc["router"], "R17 deployment file")
        check(acc["deployment"] == self.deployment["signature"] and acc["labels"] == lab["signature"],
              "deployment or label signature")
        check(self.deployment["paths"] == list(map(list, PATHS)) and self.deployment["threshold"] == 0,
              "mask IDs or threshold")
        check(dis["collisions"] == 0 and dis["roots_sha256"] == self.receipt["plans/roots.jsonl"]
              and moth["anchors_sha256"] == self.receipt["plans/anchors.jsonl"]
              and moth["branches_sha256"] == self.receipt["plans/branches.jsonl"]
              and forks["mothers"] == self.hashes["checks/mothers.json"], "unlinked manifests")
        for f in ("results/labels.csv", "results/branch_index.csv", "results/mother_index.csv"):
            check(lab["files"][f] == self.receipt[f], "unlinked label", f)
        for f in ("results/dev_methods.csv", "results/dev_interventions.csv"):
            check(self.deployment["source"][f] == self.receipt[f], "unlinked dev record", f)
        for f in ("src/labels17.py", "src/ridge17.py", "src/collect17.py"):
            self.read(f)
        self.sources.update(run=acc["signature"], deployment=acc["deployment"],
                            collection=self.cs, labels=lab["signature"], disjoint=dis["signature"],
                            split="dev", unit="One intervention then P42. R17 dev selected lambda.",
                            match_fields=MATCH, noise_sha256=NOISE, mask_order=MASKS)
        self.inputs()

    def read(self, name):
        check(name in self.receipt, "not receipted", name)
        b = (ARCHIVE / name).read_bytes()
        digest = sha(b)
        check(digest == self.receipt[name], "digest mismatch", name)
        self.hashes[name] = digest
        return b

    def obj(self, name):
        return json.loads(self.read(name))

    def plan(self, name):
        return [json.loads(line) for line in self.read("plans/"+name+".jsonl").splitlines()]

    def table(self, name):
        rows = csv.DictReader(io.StringIO(self.read("results/"+name+".csv").decode()))
        self.headers[name] = rows.fieldnames
        return list(rows)

    def inputs(self):
        roots = self.plan("roots")
        self.roots = unique((r for r in roots if r["split"] == "dev"), ["root_key"])
        tasks = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
        check(len(self.roots) == 640 and {(r["suite"], r["task_id"], r["root_index"])
              for r in self.roots.values()} == set(itertools.product(tasks, range(10), range(16))),
              "dev layout")
        for key, r in self.roots.items():
            check(key == sign([17042, "dev", r["suite"], r["task_id"], r["root_index"], r["attempt"]])
                  and r["slot"] == r["root_index"] % 4
                  and r["limit"] == (700 if r["suite"] == "libero_10" else 400), "root", key)
        self.anchors = unique((r for r in self.plan("anchors") if r["root_key"] in self.roots),
                              ["root_key", "j"])
        self.branches = unique((r for r in self.plan("branches") if r["root_key"] in self.roots
                               and r["kind"] != "null"), ["root_key", "j", "kind"])
        self.labels = unique((r for r in self.table("labels") if r["split"] == "dev"), ["branch_key"])
        self.gates = unique(self.table("dev_interventions"), ["branch_key"])
        self.methods = unique(self.table("dev_methods"), ["method"])
        self.mims = unique((r for r in self.table("mother_index") if r["split"] == "dev"), ["key"])
        self.bims = unique((r for r in self.table("branch_index")
                           if r["split"] == "dev" and r["kind"] != "null"), ["key"])
        check(set(self.mims) == set(self.roots)
              and set(self.anchors) == set(itertools.product(self.roots, range(3))), "anchor coverage")
        check(set(self.labels) == set(self.gates)
              == {v["key"] for v in self.branches.values() if v["kind"] == "u"}
              and len(self.labels) == 1920, "gate coverage")
        check(set(self.bims) == {r["key"] for r in self.branches.values()}
              and len(self.bims) == len(self.branches), "branch coverage")
        expected = set()
        for (rk, j), a in self.anchors.items():
            expected.add((rk, j, "u"))
            if a["proposal"] != 1:
                expected.add((rk, j, "123"))
        check(expected == set(self.branches), "123 reuse")
        self.layout = {}
        for key, row in self.mims.items():
            self.layout.setdefault(int(row["wave"]), {})[key] = row
        check(len(self.layout) == 160, "dev waves")

    def load(self, w, j, kind, expected):
        path = (f"collection/mother/{w:04d}.json" if kind == "mother" else
                f"collection/branch/{w:04d}_{j}_{kind}.json")
        doc = self.obj(path)
        same(doc, signature=self.cs, wave=w, j=j, kind=kind)
        check(self.raw[path] == self.hashes[path] and sign(doc["rows"]) == doc["sha256"], path)
        rows = unique(doc["rows"], ["root_key"])
        check(set(rows) == set(expected), "missing or unexpected root", path)
        for rk, row in rows.items():
            b = expected[rk]
            idx = self.mims[rk] if kind == "mother" else self.bims[b["key"]]
            validate(row, self.roots[rk], b, idx, path)
        return rows

    def wave(self, w):
        rootset = self.layout[w]
        check({self.roots[k]["slot"] for k in rootset} == set(range(4)), "B4 wave", w)
        moms = self.load(w, -1, "mother", {k: dict(step=0, id=0, j=-1, wave=w, key=k, kind="mother")
                                           for k in rootset})
        out = []
        for j in range(3):
            groups = {}
            for kind in ["u", "123"]:
                members = {rk: self.branches[rk, j, kind] for rk in rootset
                           if (rk, j, kind) in self.branches}
                groups[kind] = self.load(w, j, kind, members) if members else {}
            for rk, mom in moms.items():
                out.append(self.triple(rk, w, j, mom, groups["u"][rk], groups["123"].get(rk)))
        return out

    def triple(self, rk, w, j, mom, urow, brow):
        r, a = self.roots[rk], self.anchors[rk, j]
        T, slot = len(mom["plans"]), r["slot"]
        lo, hi = T*j//3, T*(j+1)//3
        check(T >= 3, rk, "T")
        i = lo + int(sign([17043, rk, j]), 16) % (hi-lo)
        p, step = mom["plans"][i], i*8
        uid = p["proposal"]
        check(1 <= uid <= 20 and (brow is None) == (uid == 1), "dedup", rk, j)
        same(a, wave=w, slot=slot, step=step, proposal=uid)
        ub = self.branches[rk, j, "u"]
        bb = self.branches.get((rk, j, "123"), ub)
        for plan, v in [(ub, uid), (bb, 1)]:
            same(plan, wave=w, slot=slot, step=step, id=v, key=sign([rk, step, v, "P42", self.cs]))
        brow = urow if brow is None else brow
        pu, pb = urow["plans"][0], brow["plans"][0]
        for field in MATCH:
            check(p[field] == pu[field] == pb[field], rk, step, "state mismatch", field)
        key, key123 = ub["key"], bb["key"]
        l, d = self.labels[key], self.gates[key]
        r0, ru, rb = [int(v["success"]) for v in [mom, urow, brow]]
        y, yb = ru-r0, rb-r0
        same(l, root_key=rk, suite=r["suite"], task_id=r["task_id"], root_index=r["root_index"],
             wave=w, slot=slot, j=j, k=3, step=step, T=T, limit=r["limit"], u=uid, mask=MASKS[uid],
             state=p["state"], input_sha256=p["input_sha256"], noise=p["noise_sha256"],
             R0=r0, R=ru, R123=rb, y=y, y123=yb, key123=key123, reuse123=(uid == 1),
             mother=self.mims[rk]["source"], branch=self.bims[key]["source"],
             branch123=self.bims[key123]["source"])
        for suf, row, plan in [("0", mom, p), ("", urow, pu), ("123", brow, pb)]:
            same(l, **{"steps"+suf: row["steps"], "terminal"+suf: row["terminal"],
                       "action"+suf: plan["action_sha256"]})
        g16, g17 = float(d["gate16"]), float(d["gate17"])
        check(all(math.isfinite(v) for v in [g16, g17, p["score"], p["gap"]])
              and float(l["gate"]) == g16 == p["gate"] and p["score"] == float(l["score"])
              and p["gap"] == float(l["gap"]) and float(l["q"]) == float(d["q"]) == 1/1920,
              "score/weight", key)
        same(d, root_key=rk, step=step, proposal=uid, y=y, y123=yb, accept16=g16 > 0,
             accept17=g17 > 0, missed=(y > 0 and g17 <= 0))
        return dict(root_key=rk, suite=r["suite"], task_id=r["task_id"], root_index=r["root_index"],
                    wave=w, slot=slot, j=j, step=step, T=T, state=p["state"], u=uid, mask=MASKS[uid],
                    score=p["score"], gap=p["gap"], reuse123=int(uid == 1), R0=r0, RU=ru, R123=rb,
                    y=y, y123=yb, gate16=g16, gate17=g17, accept16=int(g16 > 0), accept17=int(g17 > 0),
                    **context(mom["commands"], step), input_sha256=p["input_sha256"],
                    rgb_sha256=p["rgb_sha256"], proprio_sha256=p["proprio_sha256"],
                    noise_sha256=p["noise_sha256"], remaining=p["remaining"],
                    mother=l["mother"], branch_key=key, branch=l["branch"], key123=key123,
                    branch123=l["branch123"], action0=l["action0"], actionU=l["action"],
                    action123=l["action123"], steps0=mom["steps"], stepsU=urow["steps"],
                    steps123=brow["steps"], terminal0=mom["terminal"], terminalU=urow["terminal"],
                    terminal123=brow["terminal"])


def counts(rows):
    return dict(n=len(rows), roots=len({r["root_key"] for r in rows}))


def pair(rows, x, y):
    groups = {s: [r for r in rows if (r[x], r[y]) == val] for s, val in
              {"wins": (1, 0), "losses": (0, 1), "both_success": (1, 1), "both_fail": (0, 0)}.items()}
    w, l = groups["wins"], groups["losses"]
    check(sum(map(len, groups.values())) == len(rows), "binary outcomes")
    return dict(**counts(rows), **{k: len(v) for k, v in groups.items()},
                **{k+"_roots": counts(v)["roots"] for k, v in groups.items()},
                nonzero_roots=counts(w+l)["roots"], net=len(w)-len(l),
                mean=((len(w)-len(l))/len(rows) if rows else None))


def gated(rows, v, flag):
    return [r for r in rows if r["accept"+v] == flag]


def event_table(rows):
    result = []
    for e in EVENTS:
        rr = [r for r in rows if r["prev_event"] == e]
        out = dict(prev_event=e, **counts(rr), no_prior_block=sum(r["step"] == 0 for r in rr))
        for title, x, y in [("u", "RU", "R0"), ("b123", "R123", "R0"), ("u_vs_123", "RU", "R123")]:
            hit = pair(rr, x, y)
            out.update({title+"_"+k: v for k, v in hit.items() if k not in ("n", "roots")})
        for v in ["16", "17"]:
            for flag, desc in [(1, "accept"), (0, "reject")]:
                hits = pair(gated(rr, v, flag), "RU", "R0")
                out.update({"r"+v+"_"+desc+"_"+k: value for k, value in hits.items()})
                if flag:
                    out["r"+v+"_gain_per_anchor"] = hits["net"]/len(rr) if rr else None
        result.append(out)
    check(sum(r["n"] for r in result) == len(rows), "event coverage")
    return result


def summary(rows, a):
    check(len(rows) == 1920 and Counter(r["root_key"] for r in rows) == Counter(dict.fromkeys(a.roots, 3)),
          "completeness")
    unique(rows, ["root_key", "step"])
    unique(rows, ["branch_key"])
    check(len({r["key123"] for r in rows} | {r["branch_key"] for r in rows}) == len(a.branches) == 3518,
          "fork key coverage")
    stats = dict(**counts(rows), reuse123=sum(r["reuse123"] for r in rows),
                 distinct_forks=len(a.branches), u_vs_p=pair(rows, "RU", "R0"),
                 b123_vs_p=pair(rows, "R123", "R0"), gate={}, cells={},
                 u_vs_123={"all": pair(rows, "RU", "R123"),
                           "different": pair([r for r in rows if r["u"] != 1], "RU", "R123")})
    for i in range(8):
        cell = f"{i:03b}"
        rr = [r for r in rows if f"{r['R0']}{r['RU']}{r['R123']}" == cell]
        obj = counts(rr)
        for version in ["16", "17"]:
            obj["accept"+version] = counts(gated(rr, version, 1))
            obj["reject"+version] = counts(gated(rr, version, 0))
        stats["cells"][cell] = obj
    stats["cell_order"] = ["R0", "RU", "R123"]
    best3 = sum(max(r["R0"], r["RU"], r["R123"]) for r in rows)
    best2 = sum(max(r["R0"], r["R123"]) for r in rows)
    stats["hindsight"] = dict(three_success=best3, two_success=best2, added=best3-best2,
                               mean_difference=(best3-best2)/len(rows))
    check(best3-best2 == stats["cells"]["010"]["n"], "hindsight decomposition")
    for method, take in {"P42": lambda r: False, "BS2-42": lambda r: True,
                         "Selector": lambda r: True, "R16": lambda r: r["accept16"],
                         "R17": lambda r: r["accept17"], "oracle": lambda r: r["y"] > 0}.items():
        field = "R123" if method == "BS2-42" else "RU"
        yes = pair([r for r in rows if take(r)], field, "R0")
        no = pair([r for r in rows if not take(r)], field, "R0")
        g = yes["net"]/len(rows)
        source = a.methods[method]
        same(source, wins=yes["wins"], losses=yes["losses"], nonzero_roots=yes["nonzero_roots"])
        check(abs(g-float(source["G"])) < 1e-12 and
              abs(yes["n"]/len(rows)-float(source["split_rate"])) < 1e-12, "method", method)
        for name, x in [("accept", yes), ("reject", no)]:
            for k in ("n", "roots", "wins", "losses", "nonzero_roots"):
                same(source, **{name+"_"+k: x[k]})
        if method in ("R16", "R17"):
            stats["gate"][method] = dict(accept=yes, reject=no, G=g)
    check(stats["reuse123"] == 322, "reuse123")
    for x, wl in [(stats["u_vs_p"], (10, 15)), (stats["b123_vs_p"], (11, 16)),
                  (stats["gate"]["R17"]["accept"], (2, 5))]:
        check((x["wins"], x["losses"]) == wl, x, wl)
    stats["pre_anchor"] = dict(no_prior_block=sum(r["step"] == 0 for r in rows),
                               unknown_command=sum(r["step"] > 0 and r["prev_event"] == "unknown" for r in rows),
                               block_counts=dict(Counter(r["prev_event"] for r in rows)),
                               last_change=dict(Counter(r["last_event"] for r in rows)))
    stats["scope"] = ("R17 dev used for lambda selection. Three correlated anchors per root. "
                      "One intervention then P42. No adjacent routing or causal switch estimate.")
    return stats


def as_csv(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def as_json(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)+"\n").encode()


def emit(files, verify):
    for name, payload in files.items():
        dest = HERE/name
        if verify or dest.exists():
            check(dest.is_file() and dest.read_bytes() == payload, "reconstruction mismatch", name)
    if verify:
        return
    for name, payload in files.items():
        dest = HERE/name
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, prefix="."+dest.name+".") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        temp = Path(f.name)
        try:
            check(temp.read_bytes() == payload, name)
            os.replace(temp, dest)
        finally:
            temp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true", help="Reconstruct from the raw archive and only compare")
    opt = p.parse_args()
    a = Archive()
    rows = []
    for n, w in enumerate(sorted(a.layout), start=1):
        rows.extend(a.wave(w))
        if n % 40 == 0:
            print(f"R18A dev matched {n}/160 waves, {len(rows)} anchors", flush=True)
    rows.sort(key=lambda r: (r["wave"], r["slot"], r["j"]))
    stats = summary(rows, a)
    discordant = [r for r in rows if r["y"]]
    check(len(discordant) == 25, "nonzero y")
    events = event_table(rows)
    files = {"results/dev_triples.csv": as_csv(rows),
             "results/dev_discordant.csv": as_csv(discordant),
             "results/dev_events.csv": as_csv(events),
             "results/dev_summary.json": as_json(stats)}
    ref = {}
    for path, marker in [(ARCHIVE.parent/"R10F/src/adapter/eval_libero.py", "np.sign(-(2.0 * actions[:, -1] - 1.0))"),
                         (Path("/home/jmguo/miniconda3/envs/easywam/lib/python3.10/site-packages/robosuite/"
                               "models/grippers/panda_gripper.py"), "-1 => open, 1 => closed")]:
        content = path.read_bytes()
        check(marker.encode() in content, "gripper polarity", str(path))
        ref[str(path)] = dict(sha256=sha(content), marker=marker)
    a.sources.update(status="PASS", matched=len(rows), nonzero=len(discordant),
                     group_counts={"roots": len(a.roots), "waves": len(a.layout), "forks": len(a.branches)},
                     gripper_references=ref, mapping={
                         "R0": "collection/mother rows.success at the root; labels.R0",
                         "RU": "collection/branch kind u rows.success; labels.R",
                         "R123": "kind 123 rows.success or reuse RU if u=1; labels.R123",
                         "y,y123": "RU-R0 and R123-R0, terminal success minus P42",
                         "gate16": "mother.plans[step//8].gate and dev_interventions.gate16",
                         "gate17": "dev_interventions.gate17, selected R17 score. Both use strict >0.",
                         "u,mask": "mother anchor proposal ID, physical blocks via deployment.paths",
                         "prev_event": "mother.commands[step-8:step,6], compare first to step-9 when available. "
                                       "+1 close, -1 open, 0 or no previous block unknown. No settling commands.",
                         "last_event": "latest observed +/- sign change strictly before step, none if absent",
                         "last_event_age": "step minus zero-based change command index, blank when no change",
                         "event_table": "All means per named subset. r*_gain_per_anchor uses all anchors in event. "
                                        "Rows can share roots. Missing means have zero denominator.",
                         "replay": "Root key, j, step, slot. Hash equality before fork. First intervention only, "
                                   "all later IDs 0. Commands trimmed at the actual terminal step.",
                         "scope": "Only dev. Excludes null replays, smoke, train and all evaluation episodes."},
                     output_sha256={k: sha(v) for k, v in files.items()})
    files["checks/dev_sources.json"] = as_json(a.sources)
    emit(files, opt.verify)
    print("R18A dev", "verified" if opt.verify else "written", stats["hindsight"],
          "u vs 123", stats["u_vs_123"]["all"], flush=True)


if __name__ == "__main__":
    main()
