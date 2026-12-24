"""The sole scheduler for L30. Initial states always come from native Wan and seed 42."""

import csv
import fcntl
import json
import os
import subprocess
import time
import traceback
from common import OUT, CASES, STATS, SHA, DIT, STEPS, read, save, digest, bind
from devices import snapshot, env_for, now
from evaluate import db_path, rows
from train30 import shards

TRAIN, EASY = os.environ["TRAIN"], os.environ["EASY"]
CHECK = OUT / "checks"
LOG = OUT / "logs"
STAGE = CHECK / "stage.json"
INTERVAL = 1800


def record(event, **kwargs):
    row = dict(event=event, utc=now(), **kwargs)
    with (LOG / "events.jsonl").open("a") as f:
        print(json.dumps(row, ensure_ascii=False), file=f)
    print(row, flush=True)


def report():
    from report30 import publish

    publish()


def stage(label, **details):
    record("stage", label=label, **details)
    save(STAGE, dict(label=label, utc=now(), **details))
    report()


def monitor():
    info = read(STAGE)
    data = dict(utc=now(), stage=info, devices=snapshot(), training={})
    for p in [*(OUT / "training").glob("*/progress.json"), *(OUT / "dry").glob("*/*/progress.json")]:
        status = read(p)
        metric_file = p.parent / "metrics.csv" if "dry" in p.parts else OUT / "train_metrics.csv"
        with metric_file.open() as f:
            tail = [v for v in csv.DictReader(f) if v["model"] == status["model"]][-6:]
        data["training"][str(p.relative_to(OUT))] = dict(
            progress=status, last_metrics=tail, age_s=time.time() - status["unix"]
        )
    if "case" in info:
        case = info["case"]
        joblist = read(OUT / f"plans/{case}.json")["jobs"]
        counts = [rows(db_path(case, j)) for j in joblist]
        n = sum(len(x) for x, _ in counts)
        elapsed = time.time() - info["started"]
        data.update(
            episodes=n,
            errors=sum(len(e) for _, e in counts),
            elapsed_s=elapsed,
            eta_s=elapsed * (2000 - n) / n if n else None,
        )
    with (LOG / "monitor.jsonl").open("a") as f:
        print(json.dumps(data, ensure_ascii=False), file=f)
    save(CHECK / "monitor.json", data)
    report()


def run_many(tasks, allow_failure=False):
    running = []
    for tag, cmd, env in tasks:
        path = LOG / f"{tag}.log"
        record("launch", tag=tag, cmd=cmd, visible=env.get("CUDA_VISIBLE_DEVICES"))
        with path.open("a") as f:
            p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        running.append((tag, p, path))
    failures = []
    deadline = time.monotonic() + INTERVAL
    while running:
        for tag, p, path in running.copy():
            code = p.poll()
            if code is None:
                continue
            running.remove((tag, p, path))
            record("exit", tag=tag, code=code)
            if code:
                with path.open("rb") as f:
                    f.seek(max(0, path.stat().st_size - 16000))
                    tail = f.read().decode(errors="replace")
                record("failure", tag=tag, tail=tail[-4000:])
                failures.append((tag, code, tail))
        if time.monotonic() >= deadline:
            monitor()
            deadline += INTERVAL
        if running:
            time.sleep(1)
    if failures and not allow_failure:
        raise RuntimeError(f"Process {failures[0][0]} exited with {failures[0][1]}. Check logs.")
    return failures


def ready(ids):
    # User has enabled sharing all eight cards. Recheck available memory before each job.
    while True:
        cur = snapshot()
        if set(cur["eligible"]) >= set(ids):
            return
        stage("WAIT_FOR_RESERVED_UUIDS", required=ids, eligible=cur["eligible"])
        monitor()
        time.sleep(INTERVAL)


def pool():
    while True:
        first = snapshot()
        candidates = first["eligible"]
        if len(candidates) != 8:
            stage("WAIT_MEMORY", details="物理卡 0–7 暂无足够空闲显存。未创建 CUDA 上下文。")
            monitor()
            time.sleep(INTERVAL)
            continue
        time.sleep(5)
        idle = set(snapshot()["eligible"])
        candidates = [i for i in candidates if i in idle]
        if len(candidates) != 8:
            continue
        stage("GPU_PROBE", candidates=candidates)
        failures = run_many(
            [(f"health_{i}", [EASY, "src/devices.py", "probe"], env_for([i])) for i in candidates], True
        )
        failed = {t for t, _, _ in failures}
        cards = [i for i in candidates if f"health_{i}" not in failed]
        if not cards:
            raise RuntimeError("No eligible candidate passed CUDA/BF16/EGL validation")
        assert all(read(CHECK / f"health_{i}.json")["bf16"] for i in cards)
        ready(cards)
        return cards


def run_ddp(name, cfg, dry, trial=False):
    cards = cfg["cards"]
    ready(cards)
    tag = ("dry_" + cfg["attempt"] if dry else "train") + "_" + name
    stage(tag, config=cfg)
    cmd = [
        TRAIN,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={len(cards)}",
        "src/train30.py",
        name,
    ]
    if dry:
        cmd.append("--dry")
    if trial:
        cmd.append("--trial")
    return run_many([(tag, cmd, env_for(cards))], dry)


def gate1(cards):
    init = read(CHECK / "initialization.json")
    cfg = dict(
        cards=cards,
        sharing=True,
        optimizer="DDP + sharded FP32 fused AdamW and EMA",
        allocator_reserve_gib=5,
        shards=shards(len(cards), 10),
        micro_cap=10,
        accum=len(shards(len(cards), 10)[0]),
        workers=max(2, min(4, (len(os.sched_getaffinity(0)) // len(cards) - 2) // 2)),
        pack=False,
        recompute=False,
        init_sha256=init["init_sha256"],
        stats=read(STATS)["sha256"],
        attempt="a0",
    )
    save(CHECK / "run_config.json", cfg)
    stage("GATE0_PASS", cards=cards, config=cfg)
    ready(cards)
    stage("TAIL_CHECK")
    run_many([("tail", [TRAIN, "src/tail_speed.py"], env_for([cards[0]]))])
    cfg["pack"] = read(CHECK / "tail_speed.json")["pack"]
    attempts = []
    for k in range(5):
        cfg.update(attempt=f"a{k}", shards=shards(len(cards), cfg["micro_cap"]))
        cfg["accum"] = len(cfg["shards"][0])
        save(CHECK / "run_config.json", cfg)
        dry = {}
        reason = ""
        for name in ("M0", "M1"):
            errors = run_ddp(name, cfg, True)
            if errors:
                if any(
                    "out of memory" in tail.lower() or "outofmemoryerror" in tail.lower()
                    for _, _, tail in errors
                ):
                    reason = "OOM"
                    break
                raise RuntimeError(f"{name} dry-run failed. See {errors[0][0]}.log")
            info = read(OUT / "dry" / cfg["attempt"] / name / "done.json")
            assert info["step"] == 100 and info["finite"] and not info["unused"] and info["config"] == cfg
            dry[name] = info
            if info["min_free_gib"] < 4:
                reason = "under 4 GiB margin"
                break
        attempts.append(dict(config=cfg.copy(), results=dry, reason=reason))
        save(CHECK / "attempts.json", attempts)
        if not reason:
            assert set(dry) == {"M0", "M1"}
            from speed30 import check_options

            return check_options(cfg, dry, run_ddp, stage, attempts)
        if cfg["recompute"]:
            if cfg["micro_cap"] == 1:
                break
            cfg.update(micro_cap=max(1, cfg["micro_cap"] // 2))
        cfg["recompute"] = True
    raise RuntimeError("No memory-safe 100-step pair")


def eval_round(case, cards):
    import time

    ready(cards)
    run_many([("plan_" + case, [EASY, "src/evaluate.py", case, "--plan"], os.environ.copy())])
    began = time.time()
    stage("EVAL", case=case, started=began, cards=cards)
    plan = read(OUT / f"plans/{case}.json")
    for retry in range(2):
        if retry:
            ready(cards)
            stage("EVAL_REPAIR", case=case, started=began, cards=cards)
        tasks = [(f"eval_{case}_{i}_{retry}", [EASY, "src/evaluate.py", case], env_for([i])) for i in cards]
        failures = run_many(tasks, True)
        complete = sum(len(rows(db_path(case, job))[0]) for job in plan["jobs"])
        record("coverage", case=case, completed=complete, workers_failed=len(failures))
        if complete == 2000:
            break
        if complete == 0:
            raise RuntimeError(f"No valid {case} episodes, inspect infrastructure before retry")
    assert complete == 2000
    save(LOG / f"eval_{case}_times.json", dict(started=began, ended=time.time()))
    from analysis30 import collect

    collect(case)
    stage("EVAL_COMPLETE", finished=case)


def pipeline():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("TMUX")
    assert (
        not (OUT / "training").exists() and not (OUT / "dry").exists() and not (OUT / "recordings").exists()
    )
    assert digest(DIT) == SHA and read(CHECK / "initialization.json")["sha256"] == SHA
    assert read(CHECK / "model_tests.json")["status"] == read(CHECK / "data_tests.json")["status"] == "PASS"
    assert read(CHECK / "data_tests.json")["file_sha256"] == digest(STATS)
    assert digest(OUT / "weights/initial.pt") == read(CHECK / "initialization.json")["init_sha256"]
    assert len(read(CHECK / "sampler_test.json")) == 8
    assert read(CHECK / "history.json")["R05 C"]["hashes"] == 2000
    bind(read(STATS))
    cards = pool()
    assert cards == list(range(8))
    stage("ADAM_CHECK", cards=cards)
    run_many(
        [
            (
                "adam_check",
                [
                    TRAIN,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc_per_node=8",
                    "src/check_shards.py",
                ],
                env_for(cards),
            )
        ]
    )
    assert read(CHECK / "adam_equivalence.json")["status"] == "PASS"
    save(CHECK / "gate0.json", dict(status="PASS", utc=now(), cards=cards))
    cfg = gate1(cards)
    formal(cfg)


def formal(cfg):
    assert not (OUT / "training").exists() and not (OUT / "recordings").exists()
    assert read(CHECK / "dry_pass.json")["config"] == cfg
    assert cfg["cards"] == list(range(8))
    run_ddp("M0", cfg, False)
    assert read(OUT / "training/M0/done.json")["step"] == STEPS
    ecards = pool()
    assert ecards == cfg["cards"]
    primary = ecards[0]
    stage("BASELINE_LATENCY", card=primary)
    run_many([("latency_M0", [EASY, "src/inference.py", "--baseline"], env_for([primary]))])
    from health30 import BASE, check

    for case in BASE:
        eval_round(case, ecards)
    stage("BASELINE_AUDIT", required=list(BASE))
    passed = check()
    stage("BASELINE_PASS" if passed else "BASELINE_BLOCKED")
    if not passed:
        raise RuntimeError("M0 E0a and E0b_N7 did not pass baseline health. See checks/baseline_health.json")
    assert read(OUT / "summary_metrics.json")["baseline_health"]["status"] == "PASS"
    assert (OUT / "RETURN.md").read_bytes() == (OUT.parent / "RETURN.md").read_bytes()
    run_ddp("M1", cfg, False)
    assert read(OUT / "training/M1/done.json")["step"] == STEPS
    ecards = pool()
    assert ecards == cfg["cards"]
    stage("LATENCY", card=primary)
    run_many([("latency", [EASY, "src/inference.py"], env_for([primary]))])
    for case in CASES:
        if case not in BASE:
            eval_round(case, ecards)
    ready([primary])
    stage("PROBES")
    run_many([("probes", [TRAIN, "src/probes.py"], env_for([primary]))])
    stage("ANALYSIS")
    run_many([("analysis", [TRAIN, "src/analysis30.py", "final"], os.environ.copy())])
    stage("COMPLETE")
    from report30 import verify

    verify()


if __name__ == "__main__":
    with (CHECK / "controller.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if os.sys.argv[1:] == ["--after-initial-dry"]:
                from speed30 import check_options, validate
                from report30 import patch

                assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("TMUX")
                assert not (OUT / "training").exists() and not (OUT / "recordings").exists()
                assert (
                    read(CHECK / "gate0.json")["status"] == "PASS"
                    and read(CHECK / "adam_equivalence.json")["status"] == "PASS"
                )
                cfg = read(CHECK / "run_config.json")
                assert cfg["attempt"] == "a1" and cfg["cards"] == list(range(8))
                assert (
                    cfg["init_sha256"] == read(CHECK / "initialization.json")["init_sha256"]
                    and digest(STATS) == read(CHECK / "data_tests.json")["file_sha256"]
                )
                assert read(CHECK / "scheduling_transition.json")["dry_exit"] == 0
                dry = {
                    name: validate(read(OUT / f"dry/a1/{name}/done.json"), cfg, 100) for name in ("M0", "M1")
                }
                assert all(d["min_free_gib"] >= 4 for d in dry.values())
                attempts = read(CHECK / "attempts.json")
                attempts = [d for d in attempts if d["config"]["attempt"] != "a1"]
                attempts.append(dict(config=cfg, results=dry, reason=""))
                save(CHECK / "attempts.json", attempts)
                record("exit", tag="dry_a1_M1", code=0)
                patch()
                stage("FIRST_DRY_PAIR", config=cfg)
                monitor()
                cfg = check_options(cfg, dry, run_ddp, stage, attempts)
                formal(cfg)
            else:
                assert len(os.sys.argv) == 1
                pipeline()
        except BaseException as exc:
            traceback.print_exc()
            record("controller_error", error=repr(exc), traceback=traceback.format_exc())
            old = read(STAGE) if STAGE.exists() else {}
            stage("STOPPED", error=repr(exc), prior=old.get("label"))
            raise
