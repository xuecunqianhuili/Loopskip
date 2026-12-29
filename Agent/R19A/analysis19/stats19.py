"""R19A paired closure and synchronized B1 statistics. CPU only.

The producer verifies the simulator, model, noise, initial state and input
signatures. A pairing_key must represent the complete domain-specific identity.
"""
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

CASES = ("F60", "U36", "P42", "BS2-42")
TARGET = "BS2-42"
REFS = ("P42", "U36", "F60")
DOMAINS = {"libero": "LIBERO", "robotwin": "RoboTwin-Dev200", "robocasa_gr1": "RoboCasa-GR1"}
N = {"libero": 2000, "robotwin": 200, "robocasa_gr1": 1200}
DEV_LIMIT = ("仅适用于 RoboTwin-Dev200 研发子集。50 个任务各取 clean 与 randomized 两种模式，"
             "每个任务在每种模式下有 2 个唯一场景。每种模式 100 局，每条路径合计 200 局。"
             "结果不能替代官方完整基准，也不能证明独立泛化或路径等效。")
BOOT = 20_000
SEED = 42
SUITES = {"libero_spatial": "Spatial", "libero_object": "Object",
          "libero_goal": "Goal", "libero_10": "Long"}
GR1_NOVEL = {"Cuttingboard": 5, "Placemat": 4, "Plate": 4, "Tray": 5}


def _require(x, message):
    if not x:
        raise ValueError(message)


def _pack(x):
    return (json.dumps(x, ensure_ascii=False, allow_nan=False,
                       sort_keys=True, separators=(",", ":")) + "\n").encode()


def _save(path, data):
    """No partial JSON, JSONL or Markdown files on a reconnect."""
    if not isinstance(data, bytes):
        data = data.encode() if isinstance(data, str) else _pack(data)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, prefix=".stats19.") as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.replace(tmp.name, path)
        fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def _ci(a):
    return np.percentile(a, [2.5, 97.5]).tolist()


def _mcnemar(w, l):
    """Two-sided exact binomial test on discordant pairs, p=1 if none."""
    n = w + l
    k = min(w, l)
    den = 1 << n
    c = total = 1
    for j in range(1, k + 1):
        c = c * (n - j + 1) // j
        total += c
    num = min(den, 2 * total)
    with localcontext() as context:
        context.prec = 16
        p = Decimal(num) / Decimal(den)
        return {"p_exact": float(p) if float(p) else None, "p_text": format(p, ".7g")}


def _suite(m):
    mode = m.lower().replace("-", "_")
    if not mode.startswith("libero_"):
        mode = "libero_" + mode
    return SUITES.get("libero_10" if mode == "libero_long" else mode)


def _strata(domain, mode, task):
    if domain == "libero":
        return [_suite(mode)]
    if domain == "robotwin":
        return [mode]
    if "PosttrainPnPNovelFrom" in task:
        item = task.split("PosttrainPnPNovelFrom", 1)[1].split("To", 1)[0]
        _require(item in GR1_NOVEL, "Unrecognized GR1 source fixture " + task)
        return ["Novel", "Novel / " + item]
    _require("PnP" in task and "Close" in task, "Unrecognized GR1 task " + task)
    return ["Close"]


def _check_shape(domain, rows):
    per_task = Counter((r["mode"], r["task"]) for r in rows)
    _require(len(rows) == N[domain], "wrong number of scored trials")
    _require(set(per_task.values()) == {2 if domain == "robotwin" else 50}, "bad task counts")
    modes = Counter(m for m, _ in per_task)
    if domain == "libero":
        _require(len(modes) == 4 and set(modes.values()) == {10}
                 and {_suite(m) for m in modes} == set(SUITES.values()), "LIBERO suites")
    if domain == "robotwin":
        _require(modes == {"clean": 50, "randomized": 50}
                 and len({t for _, t in per_task}) == 50, "RoboTwin-Dev200 task and mode sets")
    if domain == "robocasa_gr1":
        _require(modes == {"tabletop": 24}, "GR1 tabletop")
        families = Counter(c for m, t in per_task for c in _strata(domain, m, t))
        _require(families == {"Close": 6, "Novel": 18,
                             **{"Novel / " + k: n for k, n in GR1_NOVEL.items()}}, "GR1 task groups")


def _index(domain, cases):
    _require(set(cases) == set(CASES), "expected the four R19A paths")
    by_id = {}
    for c in CASES:
        records = {}
        identities = set()
        for row in cases[c]:
            for key in ("task", "mode", "id", "pairing_key"):
                _require(isinstance(row[key], str) and row[key].strip(), f"invalid {key} in {c}")
            _require(type(row["success"]) is bool, f"invalid success flag in {c}")
            _require(row["id"] not in records, f"duplicate id in {c} {row['id']}")
            _require(row["pairing_key"] not in identities, f"duplicate pairing_key in {c} {row['id']}")
            identities.add(row["pairing_key"])
            records[row["id"]] = row
        by_id[c] = records
    ids = sorted(set().union(*(set(index) for index in by_id.values())))
    gaps, paired = [], []
    for i in ids:
        rows = {c: by_id[c][i] for c in CASES if i in by_id[c]}
        keys = {(r["mode"], r["task"], r["pairing_key"]) for r in rows.values()}
        if len(rows) != len(CASES) or len(keys) != 1:
            gaps.append({"id": i, "missing": [c for c in CASES if c not in rows],
                         "identities": {c: [r["mode"], r["task"], r["pairing_key"]] for c, r in rows.items()}})
            continue
        cohort = {k: rows[TARGET][k] for k in ("id", "mode", "task", "pairing_key")}
        cohort["success"] = {c: rows[c]["success"] for c in CASES}
        cohort["delta"] = {ref: int(rows[TARGET]["success"]) - int(rows[ref]["success"]) for ref in REFS}
        paired.append(cohort)
    coverage = {"expected": N[domain], "available": {c: len(x) for c, x in by_id.items()},
                "union": len(ids), "matched": len(paired), "gaps": gaps,
                "unobserved_by_all_at_least": max(0, N[domain] - len(ids))}
    return coverage, paired


def _draw_counts(rows, rng):
    # Same episode indices for every method and every contrast.
    x = np.array([[r["success"][c] for r in rows] for c in CASES], np.int8)
    n = len(rows)
    index = rng.integers(n, size=(BOOT, n), dtype=np.int32)
    return x, np.stack([col[index].sum(axis=1, dtype=np.int16) for col in x]).astype(np.int32)


def _outcomes(x, counts):
    n = x.shape[1]
    totals = x.sum(axis=1).tolist()
    paths = {c: {"successes": int(k), "n": n, "rate": k / n, "percent": 100.0 * k / n}
             for c, k in zip(CASES, totals)}
    diffs = {}
    for ref in REFS:
        j = CASES.index(ref)
        delta = x[-1] - x[j]
        w, l = int((delta > 0).sum()), int((delta < 0).sum())
        both = int((x[-1] * x[j]).sum())
        diffs[ref] = {"W": w, "L": l, "net": w - l, "both_success": both,
                      "both_failure": n - both - w - l, "delta_pp": (w - l) * 100 / n,
                      "ci95_pp": _ci((counts[-1] - counts[j]) * 100.0 / n), **_mcnemar(w, l)}
    return {"n": n, "paths": paths, "comparisons": diffs}


def _score_table(domain, result):
    text = [f"### {DOMAINS[domain]} 闭环成功率", "",
            "| 范围 | E-F60 | E-U36 | E-P42 | E-BS2-42 |",
            "| --- | ---: | ---: | ---: | ---: |"]
    overall_label = "研发子集" if domain == "robotwin" else "全量"
    if domain == "robotwin":
        text[2:2] = [DEV_LIMIT, ""]
    for group, row in result["groups"].items():
        label = overall_label if group == "overall" else group
        cells = [f"{s['successes']:,}/{s['n']:,} ({s['percent']:.2f}%)" for s in row["paths"].values()]
        text.append("| " + label + " | " + " | ".join(cells) + " |")
    text.extend(["", "| 范围 | BS2-42 减参照 | W/L | 同胜 | 同败 | 净局数 | 百分点 | 95% 区间（百分点） | 双侧精确 p |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for group, row in result["groups"].items():
        label = overall_label if group == "overall" else group
        for ref, v in row["comparisons"].items():
            lo, hi = v["ci95_pp"]
            text.append(f"| {label} | {ref} | {v['W']}/{v['L']} | {v['both_success']} | {v['both_failure']} | "
                        f"{v['net']:+d} | {v['delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {v['p_text']} |")
    text.extend(["", "W 表示仅 BS2-42 成功，L 表示仅参照成功。固定任务和模式，在每层内对完整配对局有放回重抽 20,000 次，"
                 "种子 42。区间为 2.5% 与 97.5% 分位数。双侧精确 McNemar 检验仅用分歧局，零分歧时 p = 1。",
                 "", f"主比较为{overall_label} BS2-42 减 P42。两者同时改变两步深度与块分配，无法分离互补约束的独立作用。"
                 "其余比较用于解释性能与成本，未校正多重比较。未达到显著性不能证明等效。"])
    if domain == "robotwin":
        text.extend(["", "每个任务和模式仅有两局。重抽区间描述固定场景中的配对差异，"
                     "小样本可能产生很窄甚至退化的区间，无法反映未采样场景的变化。"])
    if domain == "robocasa_gr1":
        text.extend(["", "Close 包括 6 个取放后关门任务。Novel 为 18 个新颖取放任务，按起始物体所在位置另列 4 个子组。"])
    return "\n".join(text) + "\n"


def summarize(domain, cases, out):
    """Validate complete identity matches before generating any scores."""
    _require(domain in DOMAINS, "unknown benchmark")
    out = Path(out)
    coverage, paired = _index(domain, cases)
    result = {"domain": domain, "status": "INCOMPLETE", "coverage": coverage}
    if domain == "robotwin":
        result.update(benchmark=DOMAINS[domain], development_subset=True, official_full=False,
                      scope=DEV_LIMIT, per_mode={"clean": 100, "randomized": 100},
                      tasks_per_mode=50, unique_scenes_per_task_mode=2)
    if coverage["gaps"] or coverage["matched"] != N[domain]:
        if all(n == N[domain] for n in coverage["available"].values()):
            result["status"] = "UNPAIRED"
        _save(out / "coverage.json", result)
        _save(out / "coverage.md", f"### {DOMAINS[domain]} 配对待复核\n\n"
              f"四路完全匹配 {coverage['matched']:,}/{N[domain]:,}。详见 coverage.json，暂不报告成功率差或检验。\n")
        return result
    _check_shape(domain, paired)
    strata = defaultdict(list)
    for r in paired:
        strata[(r["mode"], r["task"])].append(r)
    tasks = []
    data = defaultdict(list)
    rng = np.random.default_rng(SEED)
    for (mode, task), rows in sorted(strata.items()):
        x, counts = _draw_counts(rows, rng)
        tasks.append({"task": task, "mode": mode, **_outcomes(x, counts)})
        for name in ["overall", *_strata(domain, mode, task)]:
            data[name].append((x, counts))
    groups = {}
    if domain == "libero":
        ordered = ["overall", *SUITES.values()]
    else:
        ordered = ["overall"] + sorted(set(data) - {"overall"})
    for name in ordered:
        values = data[name]
        x = np.concatenate([a for a, _ in values], axis=1)
        counts = sum(b for _, b in values)
        groups[name] = _outcomes(x, counts)
    digest = _save(out / "paired.jsonl", b"".join(_pack(r) for r in paired))
    result.update(status="COMPLETE", paired_sha256=digest, seed=SEED, draws=BOOT,
                  method="Paired episode bootstrap stratified by task and mode. Exact two-sided McNemar.",
                  target=TARGET, primary="P42", overall=groups["overall"], groups=groups, tasks=tasks)
    result["markdown_sha256"] = _save(out / "summary.md", _score_table(domain, result))
    _save(out / "summary.json", result)
    return result


def _timing_rows(groups):
    modules = None
    values = []
    for index, item in enumerate(groups):
        _require(set(item) == set(CASES), "incomplete B1 group " + str(index))
        block = []
        for c in CASES:
            row = item[c]
            pieces = row["modules_ms"]
            if modules is None:
                modules = sorted(pieces)
            _require(modules and sorted(pieces) == modules, f"missing B1 modules {c} {index}")
            _require(all(isinstance(v, (float, int)) and not isinstance(v, bool)
                         and math.isfinite(v) and v >= 0 for v in [row["total_ms"], *pieces.values()])
                     and row["total_ms"] > 0, f"invalid B1 value {c} {index}")
            block.append([row["total_ms"], *(pieces[k] for k in modules)])
        values.append(block)
    return np.asarray(values, dtype=np.float64), modules


def _timing_bootstrap(x):
    # A shared draw selects entire four-path groups, including their module times.
    n = x.shape[0]
    rng = np.random.default_rng(SEED)
    means = np.empty((BOOT, *x.shape[1:]))
    for start in range(0, BOOT, 128):
        stop = min(BOOT, start + 128)
        indices = rng.integers(n, size=(stop - start, n), dtype=np.int32)
        means[start:stop] = x[indices].mean(axis=1)
    return means


def _time_measure(x, boot):
    means = x.mean(axis=0)
    p50, p95 = np.percentile(x, [50, 95], axis=0)
    paths = {c: {"mean_ms": float(means[i]), "p50_ms": float(p50[i]),
                 "p95_ms": float(p95[i]), "ci95_mean_ms": _ci(boot[:, i])}
             for i, c in enumerate(CASES)}
    diffs = {}
    for ref in REFS:
        i = CASES.index(ref)
        delta = boot[:, -1] - boot[:, i]
        d = {"delta_ms": float((x[:, -1] - x[:, i]).mean()), "ci95_delta_ms": _ci(delta),
             "target_over_reference": None, "ci95_target_over_reference": None,
             "speedup": None, "ci95_speedup": None, "saving_pct": None, "ci95_saving_pct": None}
        if np.all(boot[:, i] > 0):
            ratio = boot[:, -1] / boot[:, i]
            d.update(target_over_reference=float(means[-1] / means[i]),
                     ci95_target_over_reference=_ci(ratio),
                     saving_pct=float(100 * (1 - means[-1] / means[i])),
                     ci95_saving_pct=_ci(100 * (1 - ratio)))
        if np.all(boot[:, -1] > 0):
            d.update(speedup=float(means[i] / means[-1]), ci95_speedup=_ci(boot[:, i] / boot[:, -1]))
        diffs[ref] = d
    return {"n": len(x), "paths": paths, "comparisons": diffs}


def _time_table(domain, result):
    text = [f"### {DOMAINS[domain]} 单请求延迟", "",
            "| 路径 | 配对输入组 | 均值 ms | p50 ms | p95 ms |",
            "| --- | ---: | ---: | ---: | ---: |"]
    if domain == "robotwin" and result["input_coverage_verified"]:
        text[2:2] = ["研发子集计时共 100 组，50 个任务在 clean 和 randomized 各取一组真实输入。"
                     "这些计时只描述当前设备和输入，不能作为官方完整基准、独立泛化或等效证明。", ""]
    elif domain == "robotwin":
        text[2:2] = ["未提供输入身份清单，仅用于复核数值计算，不能作正式 B1 验收。", ""]
    for c, r in result["overall"]["paths"].items():
        text.append(f"| E-{c} | {result['n']} | {r['mean_ms']:.3f} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} |")
    text.extend(["", "| 参照 | BS2-42 减参照 ms [95% 区间] | 参照 / BS2-42 [95% 区间] | 节省 % [95% 区间] |",
                 "| --- | ---: | ---: | ---: |"])
    for ref, v in result["overall"]["comparisons"].items():
        lo, hi = v["ci95_delta_ms"]
        slo, shi = v["ci95_speedup"]
        plo, phi = v["ci95_saving_pct"]
        text.append(f"| {ref} | {v['delta_ms']:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                    f"{v['speedup']:.4f}× [{slo:.4f}, {shi:.4f}] | "
                    f"{v['saving_pct']:+.2f} [{plo:+.2f}, {phi:+.2f}] |")
    text.extend(["", "差值为配对延迟的均值，负值表示 BS2-42 更快。加速比为参照均值除以 BS2-42 均值，"
                 "节省比例以参照均值为分母。完整输入组有放回重抽 20,000 次，种子 42，按 2.5% 和 97.5% 分位数给出区间。",
                 "", "| 模块（均值 / p50 / p95，ms） | E-F60 | E-U36 | E-P42 | E-BS2-42 |",
                 "| --- | ---: | ---: | ---: | ---: |"])
    for name, item in result["modules"].items():
        values = [f"{v['mean_ms']:.3f} / {v['p50_ms']:.3f} / {v['p95_ms']:.3f}" for v in item["paths"].values()]
        text.append("| " + name.replace("|", "\\|") + " | " + " | ".join(values) + " |")
    text.append("\n模块计时用于定位耗时。端到端延迟以独立实测总时间为准。")
    return "\n".join(text) + "\n"


def _dev_inputs(out, groups):
    """Validate the one-per-cell timing layout produced by bench19.measure."""
    if not (out / "inputs.json").exists():
        _require(not (out / "raw.jsonl").exists(), "B1 raw samples lack the input manifest")
        return None  # Purely numerical tests do not represent measured benchmark coverage.
    data = (out / "inputs.json").read_bytes()
    inputs = json.loads(data)
    _require(len(inputs) == len(groups) == 100, "RoboTwin-Dev200 requires 100 paired B1 groups")
    _require(all(r["index"] == i and isinstance(r["input_id"], str) and r["input_id"]
                 and isinstance(r["task"], str) and r["task"] and r["mode"] in ("clean", "randomized")
                 for i, r in enumerate(inputs)), "invalid B1 input manifest")
    _require(len({r["input_id"] for r in inputs}) == 100, "duplicate B1 input")
    counts = Counter((r["mode"], r["task"]) for r in inputs)
    _require(len({t for _, t in counts}) == 50 and set(counts.values()) == {1},
             "RoboTwin-Dev200 requires one input per task and mode")
    return hashlib.sha256(data).hexdigest()


def timing(domain, groups, out):
    """Compute paired estimates from complete synchronized groups, excluding warm-up.

    The caller retains raw task, mode, GPU, input, noise and order provenance.
    Each item is {case: {total_ms, modules_ms}} with one entry per path.
    """
    _require(domain in DOMAINS, "unknown benchmark")
    groups = list(groups)
    out = Path(out)
    if domain == "libero":
        _require(len(groups) == 120, "expected all 120 LIBERO groups")
    elif domain == "robotwin":
        _require(len(groups) == 100, "RoboTwin-Dev200 requires 100 paired B1 groups")
        identities_sha256 = _dev_inputs(out, groups)
    else:
        _require(len(groups) >= 100, "expected at least 100 paired B1 groups")
    x, modules = _timing_rows(groups)
    boot = _timing_bootstrap(x)
    result = {"status": "COMPLETE", "domain": domain, "n": len(groups), "target": TARGET, "primary": "P42",
              "seed": SEED, "draws": BOOT, "method": "Resample entire four-path B1 groups. Ratio of paired means.",
              "overall": _time_measure(x[:, :, 0], boot[:, :, 0]),
              "modules": {m: _time_measure(x[:, :, j], boot[:, :, j]) for j, m in enumerate(modules, 1)}}
    if domain == "robotwin":
        result.update(benchmark=DOMAINS[domain], development_subset=True, official_full=False,
                      scope=DEV_LIMIT, inputs_sha256=identities_sha256,
                      input_coverage_verified=bool(identities_sha256),
                      b1_per_mode={"clean": 50, "randomized": 50} if identities_sha256 else None)
    result["raw_sha256"] = _save(out / "timing_groups.jsonl", b"".join(_pack(g) for g in groups))
    result["markdown_sha256"] = _save(out / "timing.md", _time_table(domain, result))
    _save(out / "timing.json", result)
    return result
