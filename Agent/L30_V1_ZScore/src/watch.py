"""Independent read-only monitor. A failed controller is reported without restarting any work."""

import csv
import fcntl
import json
import math
import statistics
import subprocess
import time
from common import OUT, read, save
from devices import now
from evaluate import rows, db_path

CHECK, LOG = OUT / "checks", OUT / "logs"


def held():
    if not (CHECK / "controller.lock").exists():
        return False
    with (CHECK / "controller.lock").open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def query(cmd):
    try:
        return (
            subprocess.check_output(["nvidia-smi", *cmd], stderr=subprocess.STDOUT, timeout=12, text=True)
            .strip()
            .splitlines()
        )
    except Exception as e:
        return [repr(e)]


def record(s, why):
    info = dict(utc=now(), reason=why, stage=s, controller_running=held())
    label = s["label"]
    if label.startswith(("dry_", "train_")):
        name = label.split("_")[-1]
        dry = label.startswith("dry_")
        base = OUT / ("dry/" + s["config"]["attempt"] if dry else "training") / name
        prog = base / "progress.json"
        if prog.exists():
            progress = read(prog)
            info.update(progress=progress, age_s=time.time() - progress["unix"])
            source = (base / "metrics.csv") if dry else OUT / "train_metrics.csv"
            with source.open() as f:
                data = [
                    r
                    for r in csv.DictReader(f)
                    if r.get("model") == name and r.get("wall_s") and int(r["step"]) <= progress["step"]
                ]
            stats = {}
            for k in (
                "loss_total",
                "loss_k1",
                "loss_k2",
                "grad_norm",
                "beta2_mean",
                "beta2_std",
                "norm_B_re",
                "norm_A_re",
                "norm_e2",
                "delta2_batch",
            ):
                v = [float(r[k]) for r in data[-10:] if r[k]]
                if v and all(math.isfinite(x) for x in v):
                    stats[k] = dict(
                        n=len(v), mean=statistics.fmean(v), min=min(v), max=max(v), first=v[0], last=v[-1]
                    )
                elif v:
                    stats[k] = dict(error="non-finite")
            info["trends_last_10_logs"] = stats
            if len(data) > 1:
                first, last = data[-10:][0], data[-1]
                speed = (int(last["step"]) - int(first["step"])) / (
                    float(last["wall_s"]) - float(first["wall_s"])
                )
                info.update(
                    recent_steps_s=speed, phase_eta_s=((100 if dry else 21700) - progress["step"]) / speed
                )
    if "case" in s:
        case = s["case"]
        jobs = read(OUT / f"plans/{case}.json")["jobs"]
        counts = [rows(db_path(case, j)) for j in jobs]
        coverage = sum(len(done) for done, errors in counts)
        info.update(
            completed=coverage,
            infra_count=sum(len(errors) for done, errors in counts),
            eta_s=(time.time() - s["started"]) * (2000 - coverage) / coverage if coverage else None,
        )
    if not info["controller_running"] and label != "COMPLETE":
        info["incident"] = (LOG / "controller.log").read_text()[-3500:]
    info["gpu"] = query(
        ["--query-gpu=index,uuid,memory.used,memory.free,power.draw,temperature.gpu", "--format=csv,nounits"]
    )
    info["pmon"] = query(["pmon", "-c", "1"])
    with (LOG / "watch.jsonl").open("a") as f:
        print(json.dumps(info, ensure_ascii=False, allow_nan=False), file=f)
    save(CHECK / "watch_last.json", info)
    print(info["utc"], label, why, info.get("progress", {}).get("step"), flush=True)


def main():
    start = time.monotonic()
    while not held() and time.monotonic() - start < 90:
        time.sleep(1)
    prior_label = None
    deadline = time.monotonic() + 1800
    while True:
        try:
            s = read(CHECK / "stage.json") if (CHECK / "stage.json").is_file() else dict(label="BOOTSTRAP")
            gone = not held()
            if gone or s["label"] != prior_label or time.monotonic() >= deadline:
                if s["label"] != prior_label:
                    deadline = time.monotonic() + 1800
                due = time.monotonic() >= deadline
                record(s, "controller exit" if gone else ("1800 seconds" if due else "stage"))
                prior_label = s["label"]
                if gone:
                    return
                if due:
                    deadline += 1800
        except Exception:
            import traceback

            traceback.print_exc()
            time.sleep(10)
        time.sleep(2)


if __name__ == "__main__":
    with (CHECK / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
