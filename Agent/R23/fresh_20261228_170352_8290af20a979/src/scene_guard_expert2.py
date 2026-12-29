"""Retire only this run's active scene-build workers under real GPU contention."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import subprocess
import time

p=argparse.ArgumentParser()
p.add_argument("--work",required=True,type=Path)
p.add_argument("--run-id",required=True)
p.add_argument("--retire-id")
args=p.parse_args()
W=args.work.resolve()
RUN=args.run_id
if W!=Path(os.environ["WORK"]) or RUN!=os.environ["RUN_ID"] or W!=Path.cwd():
    p.error("Wrong run ID or working directory")


def active():
    jobs={}
    for line in (W/"logs/stages.jsonl").read_text().splitlines():
        try:
            entry=json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry["run_id"]!=RUN or entry["role"]!="scene" or not entry["gpu"].startswith("GPU-"):
            continue
        if "exit_code" in entry:
            jobs.pop(entry["id"],None)
        elif " src/scenes_expert2.py " in entry["cmd"]:
            jobs[entry["id"]]=entry
    return jobs


def retire(job):
    if not hasattr(os,"pidfd_open"):
        subprocess.run(["/usr/bin/python3","-I",__file__,"--work",str(W),"--run-id",RUN,"--retire-id",job["id"]],check=True)
        return
    pid=job["pid"]
    handle=os.pidfd_open(pid)
    try:
        argv=Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
        if (argv[2]!="src/scenes_expert2.py" or argv[argv.index("--work")+1]!=str(W)
            or argv[argv.index("--run-id")+1]!=RUN or "--shard-id" not in argv
            or argv[argv.index("--split")+1] not in ("training","calibration","dev")):
            raise ValueError("Not a scene worker owned by this run")
        signal.pidfd_send_signal(handle,signal.SIGTERM)
    finally:
        os.close(handle)


def monitor():
    low={}
    while not (W/"runtime/scene_guard.stop").exists():
        if (W/"scenes/dev/manifest.sha256").exists():
            return
        jobs=active()
        if jobs:
            gpu_text=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits"],text=True,timeout=15)
            gpus={g:(int(f),int(util)) for g,f,util in (line.split(", ") for line in gpu_text.splitlines())}
            for key,job in jobs.items():
                free,util=gpus[job["gpu"]]
                low[key]=low.get(key,0)+1 if free<2600 else 0
                stop=free<1600 or low[key]>=2
                print(json.dumps(dict(run_id=RUN,ts=time.time(),id=key,pid=job["pid"],gpu=job["gpu"],
                    free_mib=free,util=util,consecutive=low[key],retire=stop)),flush=True)
                if stop:
                    try:
                        retire(job)
                    except ProcessLookupError:
                        pass
        time.sleep(8)


if __name__=="__main__":
    if args.retire_id:
        assert hasattr(os,"pidfd_open")
        job=active().get(args.retire_id)
        if job:
            retire(job)
        sys.exit(0)
    while True:
        try:
            monitor()
            break
        except Exception as exc:
            print("GUARD_PROBE_ERROR",repr(exc),flush=True)
            time.sleep(10)
