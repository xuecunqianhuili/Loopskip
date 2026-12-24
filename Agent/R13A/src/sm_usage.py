"""Per-process SM samples on this machine. nvidia-smi's card-level utilization reads zero."""

from pathlib import Path
import json, sys, os, subprocess, time
from resources import OUT, now


def sample(physical, group):
    result = subprocess.run(
        ["nvidia-smi", "pmon", "-i", str(physical), "-c", "1"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    stats = {}
    for line in result.stdout.splitlines():
        tokens = line.split()
        if len(tokens) < 5 or not tokens[1].isdigit():
            continue
        pid = int(tokens[1])
        try:
            if os.getpgid(pid) != group:
                continue
        except ProcessLookupError:
            continue
        sm, mem = [int(x) if x.isdigit() else None for x in tokens[3:5]]
        stats[str(pid)] = dict(sm_pct=sm, memory_active_pct=mem)
    return stats


def monitor(supervisor, bench, sig):
    base = Path("/proc") / str(supervisor)
    children = base / "task" / str(supervisor) / "children"
    with (OUT / "logs" / bench / sig / f"sm-{time.time_ns()}.jsonl").open("x") as f:
        while children.exists():
            try:
                if b"control.py" not in (base / "cmdline").read_bytes():
                    break
                for pid in children.read_text().split():
                    args = (Path("/proc") / pid / "cmdline").read_bytes().split(b"\0")
                    if not any(a.endswith(b"/worker.py") for a in args):
                        continue
                    job = json.loads(args[-2])
                    if job["sig"] != sig or job["bench"] != bench:
                        continue
                    sm = sample(job["device"]["id"], int(pid))
                    if sm:
                        print(
                            json.dumps(dict(time=now(), worker=pid, job=job, sm=sm)),
                            file=f,
                            flush=True,
                        )
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            time.sleep(2)


if __name__ == "__main__":
    monitor(*sys.argv[1:])
