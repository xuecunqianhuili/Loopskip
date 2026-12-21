"""Export the Dec 2026 LIBERO snapshot or check its portable tables without a GPU."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/libero/history"
SUITES = ("spatial", "object", "goal", "long")
SUITE_MAP = dict(zip(("libero_spatial", "libero_object", "libero_goal", "libero_10"), SUITES))
KEYS = [(s, t, i) for s in SUITES for t in range(10) for i in range(50)]
KEY_NAMES = ["suite", "task_id", "init_state"]
SOURCES = {
    "base.teacher": "results/libero/baselines/teacher_loopedwam_n10",
    "base.ka1": "results/libero/baselines/loopedwam_e_ka1_n2",
    "base.ka4": "results/libero/baselines/loopedwam_e_ka4_n2",
    "FullEval.j32": "Agent/FullEval/results/j32",
    "FullEval.j8": "Agent/FullEval/results/j8",
    "R03.A": "Agent/R03_full/results/r03",
    "R03.B": "Agent/R03_comp/results/comp",
}
for prefix, folder, cases in [
    ("R04", "R04", "P1 E1 E2 E3"),
    ("R05", "R05", "A B C D E F G H I"),
    ("L30", "L30_V1_ZScore", "B0_N5 E1a E1b E1c E1d"),
    ("R06", "R06", "P1_N2 P1_N5 P1_N6 P2_N2 P2_N5"),
    ("R07", "R07", "V1 V2 V3 V4 V5"),
    ("R08", "R08", "B0_32_10_N5 B0_32_8_N5 H8_ep10_N5 H8_ep15_N5 H8_ep20_N5 H8_ep30_N5 H8_best_N2"),
    ("B", "R08B_32x10", "A0 A1 A2 A3 A4 A5 A6 A7 A8 VC V1 V2 V3 V4 M1 M2 M3"),
    ("C", "R08C_150min", "D0 D1 D2 D3"),
]:
    for case in cases.split():
        SOURCES[f"{prefix}.{case}"] = f"Agent/{folder}/results/{case}"


def require(condition, context):
    if not condition:
        raise ValueError(context)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def table(columns, rows):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def raw_rows(name, digest):
    folder = ROOT / SOURCES[name]
    case = folder.name
    if name.startswith(("B.", "C.")):
        with (folder / "episodes.jsonl").open("rb") as f:
            for line in f:
                digest.update(line)
                e = json.loads(line)
                key = (e["suite"], e["task_id"], e["init_state"])
                require(e["id"] == case and e["batches"] == [4] * e["requests"]
                        and e["requests"] == (e["steps"] + 9) // 10 > 0, (name, key))
                if name.startswith("C."):
                    require(e["noise_seed"] == (42 if case in ("D0", "D1") else 43), (name, key))
                yield key, e
        return
    if name.startswith("R08."):
        timing = json.loads((folder.parents[1] / f"logs/eval_{case}_times.json").read_bytes())
        require(timing.get("total") == 2000 and timing.get("errors") == 0 and timing.get("ended"),
                f"{name} has not completed a clean 2,000-episode run")
    files = sorted(folder.glob("libero_*/task*.json"))
    require(len(files) == 40, (name, len(files)))
    for path in files:
        raw = path.read_bytes()
        digest.update(f"{sha(raw)}  {path.relative_to(folder)}\n".encode())
        task = json.loads(raw)
        tid = int(path.stem[4:])
        require(task["suite"] == path.parent.name and task.get("task_id", task.get("task")) == tid
                and task["trials"] == len(task["episodes"]) == 50 and not task.get("errors")
                and task["successes"] == sum(e["success"] for e in task["episodes"]), path)
        for e in task["episodes"]:
            yield (SUITE_MAP[task["suite"]], tid, e["episode"]), e


def extract():
    outcomes, manifest = {}, []
    for name, source in SOURCES.items():
        digest = hashlib.sha256()
        records = {}
        protocols = set()
        fixed = name.startswith(("B.", "C."))
        for key, e in raw_rows(name, digest):
            require(key not in records and type(e["success"]) is bool, (name, key))
            state = e.get("initial_state_sha256", "") or e.get("stabilized_state_hash", "")
            frame = trajectory = ""
            if fixed:
                frame = e["first_frame_hash"]
                protocols.add(e["protocol_hash"])
                trajectory = sha(json.dumps([e[k] for k in (
                    "wave", "slot", "worker", "uuid", "egl", "planning_hashes", "actions_hash",
                    "terminal", "steps", "success")], separators=(",", ":")).encode())
                require(len(frame) == 64 and len(state) == 64, (name, key))
            records[key] = (int(e["success"]), state, frame, trajectory)
        require(set(records) == set(KEYS) and len(protocols) == int(fixed), name)
        values, states, frames, traces = zip(*(records[k] for k in KEYS))
        outcomes[name] = values
        count = sum(bool(s) for s in states)
        require(count == 2000 or name in ("base.teacher", "base.ka1"), (name, count))
        manifest.append([name, source, digest.hexdigest(), sha(bytes(values)), count,
                         sha("\n".join(states).encode()) if count else "",
                         sha("\n".join(frames).encode()) if fixed else "",
                         sha("\n".join(traces).encode()) if fixed else "",
                         next(iter(protocols), "")])
    costs = ROOT / "Agent/R08B_32x10/results"
    with (costs / "latency.csv").open() as f:
        latencies = {r["id"]: r for r in csv.DictReader(f)}
    with (costs / "summary.csv").open() as f:
        configs = list(csv.DictReader(f))
    fields = ["id", "vision", "action", "kv", "ka", "N", "d", "read", "vision_blocks",
              "action_blocks", "batches", "requests", "padding", "active_s", "b4_ms_p50",
              "b4_ms_p95", "request_ms_p50", "request_ms_p95"]
    costs_rows = []
    for config in configs:
        case = config["id"]
        require(sum(outcomes["B." + case]) == int(config["success"]), case)
        combined = {**config, **latencies[case]}
        costs_rows.append([combined[k] for k in fields])
    gear_csv = ROOT / "experiments/2026-12-15/02-gear-comparison/reports/gears.csv"
    with gear_csv.open(encoding="utf-8-sig") as f:
        header, *gears = csv.reader(f)
    return {
        "gears.csv": table(header, gears),
        "r08b_cost.csv": table(fields, costs_rows),
        "sources.csv": table(["run", "path", "raw_sha256", "outcomes_sha256", "states_present",
                              "states_sha256", "frames_sha256", "trace_sha256", "protocol_hash"], manifest),
        "outcomes.csv": table([*KEY_NAMES, *SOURCES],
                              [(*k, *(outcomes[n][i] for n in SOURCES)) for i, k in enumerate(KEYS)]),
    }


def comparisons():
    yield "FullEval.j32", "FullEval.j8"
    for x in ("R03.A", "R03.B", "R04.E3"):
        yield x, "FullEval.j32"
    for x, y in (("E1", "P1"), ("E2", "E1"), ("E3", "E1")):
        yield "R04." + x, "R04." + y
    for case in "ABCDEFGHI":
        yield "R05." + case, "R04.E3"
    yield "R05.C", "R05.B"
    yield "R05.C", "R04.E1"
    for x, y in (("b", "a"), ("c", "b"), ("d", "a")):
        yield "L30.E1" + x, "L30.E1" + y
    yield "R06.P1_N5", "L30.B0_N5"
    for x, y in (("P2_N2", "P1_N2"), ("P2_N5", "P1_N5"), ("P2_N5", "P1_N6"),
                 ("P1_N6", "P1_N5"), ("P1_N5", "P1_N2")):
        yield "R06." + x, "R06." + y
    for i in range(1, 6):
        yield f"R07.V{i}", "R06.P1_N5"
    yield "R07.V5", "R07.V3"
    for x, y in ((15, 10), (20, 10), (20, 15), (30, 10), (30, 15), (30, 20)):
        yield f"R08.H8_ep{x}_N5", f"R08.H8_ep{y}_N5"
    for case in ("B0_32_10_N5", "B0_32_8_N5"):
        yield "R08.H8_ep30_N5", "R08." + case
    yield "R08.B0_32_8_N5", "R08.B0_32_10_N5"
    yield "R08.H8_best_N2", "R08.H8_ep30_N5"
    for case in "A0 A1 A2 A3 A5 A6 A7 A8 VC V1 V2 V3 V4 M1 M2 M3".split():
        yield "B." + case, "B.A4"
    for pair in "A0-A1 A2-A3 A5-A6 V1-VC V2-VC V3-VC M2-M1 M3-M1".split():
        x, y = pair.split("-")
        yield "B." + x, "B." + y
    yield "C.D0", "B.A0"
    yield "C.D1", "B.A1"
    for x, y in ((2, 0), (3, 1), (0, 1), (2, 3)):
        yield f"C.D{x}", f"C.D{y}"


def mcnemar(w, loss):
    n = w + loss
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, loss) + 1)) / (1 << n))


def derive(inputs):
    def rows(file):
        return list(csv.DictReader(io.StringIO(inputs[file].decode("utf-8"))))

    manifest = rows("sources.csv")
    require([r["run"] for r in manifest] == list(SOURCES), "source order")
    meta = {r["run"]: r for r in manifest}
    gears = rows("gears.csv")
    require([r["gear"] for r in gears] == [f"G{i}" for i in range(7)]
            and all(int(r["matched_windows"]) == 400 for r in gears), "gear comparison")
    costs = rows("r08b_cost.csv")
    require(sorted("B." + r["id"] for r in costs) == sorted(n for n in SOURCES if n.startswith("B.")),
            "B4 matrix")
    for r in costs:
        ka = list(map(int, r["ka"].split(",")))
        require(len(ka) == int(r["N"]) and sum(6 + 6*k for k in ka) == int(r["action_blocks"])
                and 6 + 6 * int(r["kv"]) == int(r["vision_blocks"])
                and int(r["requests"]) + int(r["padding"]) == 4 * int(r["batches"])
                and 0 < float(r["b4_ms_p50"]) <= float(r["b4_ms_p95"]), r["id"])
    raw = rows("outcomes.csv")
    require(len(raw) == len(KEYS) and list(raw[0]) == KEY_NAMES + list(SOURCES), "matrix shape")
    for row, key in zip(raw, KEYS):
        require(tuple(row[c] for c in KEY_NAMES) == tuple(map(str, key)) and None not in row, key)
    data, totals = {}, []
    for name, source in SOURCES.items():
        require(all(r[name] in ("0", "1") for r in raw), name)
        v = data[name] = bytes(int(r[name]) for r in raw)
        require(sha(v) == meta[name]["outcomes_sha256"] and meta[name]["path"] == source, name)
        totals.append([name, *(sum(v[i:i + 500]) for i in range(0, 2000, 500)),
                       sum(v), len(v), f"{sum(v) / 20:.2f}", 1950 - sum(v), 1970 - sum(v)])
    for name in data:
        if name.startswith(("B.", "C.")):
            for field in ("states_sha256", "frames_sha256", "protocol_hash"):
                require(meta[name][field] and meta[name][field] == meta["B.A0"][field], (name, field))
    for x, y in (("C.D0", "B.A0"), ("C.D1", "B.A1")):
        require(meta[x]["trace_sha256"] and meta[x]["trace_sha256"] == meta[y]["trace_sha256"], (x, y))
    with (OUT.parent / "summary_2026-12-16/tasks.csv").open(encoding="utf-8-sig") as f:
        labels = {(SUITE_MAP[r["suite"]], int(r["task_id"])): r["instruction"] for r in csv.DictReader(f)}
    tasks = [[s, t, labels[s, t], *(sum(v[i:i + 50]) for v in data.values())]
             for i, (s, t, _) in enumerate(KEYS) if i % 50 == 0]
    scopes = {"all": slice(None), **{s: slice(i * 500, (i + 1) * 500) for i, s in enumerate(SUITES)}}
    pairs = []
    for x, y in comparisons():
        require(meta[x]["states_present"] == meta[y]["states_present"] == "2000"
                and meta[x]["states_sha256"] == meta[y]["states_sha256"] != "", (x, y, "state mismatch"))
        for scope, sl in scopes.items():
            a, b = data[x][sl], data[y][sl]
            counts = Counter(zip(a, b))
            w, loss = counts[1, 0], counts[0, 1]
            require(w - loss == sum(a) - sum(b), (x, y, scope))
            pairs.append([x, y, scope, len(a), sum(a), sum(b), counts[1, 1], counts[0, 0],
                          w, loss, w - loss, w + loss, f"{mcnemar(w, loss):.9g}"])
    labels = {(1, 0): "slow_only", (0, 1): "fast_only", (1, 1): "both_success", (0, 0): "both_failure"}
    transitions = []
    for scope, sl in scopes.items():
        counts = Counter((labels[a, b], labels[c, d])
                         for a, b, c, d in zip(*(data[f"C.D{i}"][sl] for i in range(4))))
        transitions.extend([scope, x, y, counts[x, y]] for x in labels.values() for y in labels.values())
    return {
        "runs.csv": table(["run", *SUITES, "success", "n", "pct", "gap_1950", "gap_1970"], totals),
        "tasks.csv": table(["suite", "task_id", "instruction", *SOURCES], tasks),
        "paired.csv": table(["X", "Y", "scope", "n", "X_success", "Y_success", "both_success",
                             "both_failure", "W", "L", "net", "discordant", "p_exact"], pairs),
        "transitions.csv": table(["scope", "from42", "to43", "count"], transitions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rebuild", action="store_true", help="regenerate from the local archives")
    mode.add_argument("--check", action="store_true", help="recompute from versioned binary outcomes")
    mode.add_argument("--audit", action="store_true", help="compare local raw data to versioned tables")
    args = parser.parse_args()
    inputs = ({f: (OUT / f).read_bytes() for f in ("sources.csv", "outcomes.csv", "gears.csv", "r08b_cost.csv")}
              if args.check else extract())
    tables = {**inputs, **derive(inputs)}
    if args.rebuild:
        OUT.mkdir(exist_ok=True)
        for file, data in tables.items():
            (OUT / file).write_bytes(data)
    else:
        for file, data in tables.items():
            require((OUT / file).read_bytes() == data, f"out of date: {file}")
    print(f"OK: {len(SOURCES)} runs x {len(KEYS)} episodes, {len(list(comparisons()))} comparisons")


if __name__ == "__main__":
    main()
