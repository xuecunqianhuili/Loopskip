"""Run a two-epoch LIBERO 32/10 iteration with an independent EMA and a wall-clock budget."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

import yaml

ROOT = Path(__file__).resolve().parents[2]
TRAIN_CONFIG = Path("results/libero/training_logs/stage1_wam_skip.yaml")
ROUTER_CONFIG = Path("results/libero/oracle_and_router_fit/stage2_wam_router.yaml")
STUDY = Path("outputs/wam_runs")
PYTHON = sys.executable
EASY = str(Path.home() / "miniconda3/envs/easywam/bin/python")


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds")


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def fixed_config(path, cfg):
    if path.exists():
        if yaml.safe_load(path.read_text()) != cfg:
            raise ValueError(f"Conflicting configuration {path}")
    else:
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def trainer_signature(pid, cfg):
    """Fail closed before signalling an external job, including in case of PID reuse."""
    proc = Path("/proc") / str(pid)
    if not proc.is_dir():
        return None
    if proc.stat().st_uid != os.getuid() or (proc / "cwd").resolve() != ROOT:
        raise RuntimeError("Different owner or working directory")
    args = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
    if not args:
        return None
    if (len(args) < 8 or Path(args[1]).name != "torchrun" or "--nproc_per_node=4" not in args
            or args[args.index("-m")+1] != "loopskip.wam.train"
            or Path(args[args.index("--config")+1]).resolve() != cfg.resolve()):
        raise RuntimeError("Unexpected torchrun command")
    return (proc / "stat").read_text().split()[21]


def validate_checkpoint(path, identity, target, per_epoch):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if identity and state["identity"] != identity:
        raise RuntimeError("Checkpoint belongs to another run")
    step = state["update"]
    if ((state["action_horizon"], state["end_prefix"]) != (32, 10) or
            divmod(step, per_epoch) != (state["epoch"], state["next_micro"]) or
            step > target or len(state["ema_trainable"]) != 5 or
            {int(v["step"]) for v in state["optimizer"]["state"].values()} != {step}):
        raise RuntimeError(f"Invalid or out-of-range checkpoint at {step}")
    if not all(torch.isfinite(v).all() for module in state["ema_trainable"].values() for v in module.values()):
        raise RuntimeError("Nonfinite EMA")
    return step, state["identity"]


def recent(path, target):
    if not path.is_file():
        return {}
    rows = [json.loads(line) for line in path.open() if line.endswith("\n")]
    if not rows:
        return {}
    last = rows[-1]
    out = dict(update=last["update"], target=target, last_update=utc(path.stat().st_mtime),
               epoch=last["epoch"], losses={k: last[k] for k in ("local", "end", "grip", "anchor")},
               grad_norm=last["grad_norm"], teacher_replays=last.get("teacher_replays", 0))
    end = len(rows) // 21 * 21
    window = []
    for i in range(end, max(0, end-210), -21):
        block = rows[i-21:i]
        if i < 42 or not all(r.get("teacher_graph") == last.get("teacher_graph") for r in block):
            break
        if len({r["schedule"] for r in block}) != 21:
            raise RuntimeError("Unbalanced gear schedule")
        window.extend(block)
    if window and (not last.get("teacher_graph") or last.get("teacher_replays")):
        sec = statistics.fmean(r["seconds"] for r in window)
        out.update(seconds_per_update=round(sec, 3), timing_steps=len(window),
                   training_hours_left=round(max(0, target-last["update"])*sec/3600, 3))
    return out


class Iteration:
    def __init__(self, args):
        self.args = args
        self.root = args.out.resolve()
        self.logs = self.root / "runs"
        self.cfgdir = self.root / "config"
        self.weights = self.root / "checkpoints"
        self.eval = self.root / "outputs" / "joint_n2"
        self.router = self.root / "outputs" / "router"
        for d in (self.logs, self.cfgdir, self.weights, self.eval, self.router):
            d.mkdir(parents=True, exist_ok=True)
        self.lock = (self.logs / "controller.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.plan_path = self.cfgdir / "iteration.json"
        if self.plan_path.exists():
            plan = json.loads(self.plan_path.read_text())
            if args.attach and args.attach != plan.get("attach"):
                raise ValueError("Another run is recorded in this directory")
            self.started = plan["start"]
            self.deadline = plan["deadline"]
            self.attached = plan.get("attach")
            self.identity = plan.get("identity")
            self.signature = plan.get("signature")
        else:
            self.started = args.started or time.time()
            self.deadline = self.started + 36000
            self.attached, self.identity = args.attach, args.identity
            if self.attached and not (self.identity and args.started):
                raise ValueError("Attachment requires --identity and --started")
            self.signature = trainer_signature(self.attached, TRAIN_CONFIG) if self.attached else None
            if self.attached and not self.signature:
                raise RuntimeError("No live trainer to attach")
        self.cfg = yaml.safe_load(TRAIN_CONFIG.read_text())
        if not self.attached:
            self.cfg["output"] = str(self.root / "outputs/stage1")
        if (self.cfg["action_horizon"], self.cfg["end_prefix"], self.cfg["microbatch"]*4) != (32, 10, self.cfg["global_batch"]):
            raise ValueError("This runner requires 32/10, four ranks and one microbatch per update")
        self.train_path = self.cfgdir / "stage1.yaml"
        self.route_path = self.cfgdir / "stage2.yaml"
        fixed_config(self.train_path, self.cfg)
        self.base = Path(self.cfg["output"])
        self.live = self.base / "latest.pt"
        self.metrics = self.base / "metrics.jsonl"
        info = json.loads((Path(self.cfg["data"]) / "info.json").read_text())
        self.per_epoch = math.ceil(info["windows"] / self.cfg["global_batch"])
        self.target = self.per_epoch * 2
        self.pinned = self.weights / f"resume_{self.target}.pt"
        self.snapshot = self.weights / f"ema_{self.target}.pt"
        route = yaml.safe_load(ROUTER_CONFIG.read_text())
        route.update(checkpoint=str(self.snapshot), output=str(self.router), family="joint")
        fixed_config(self.route_path, route)
        self.stage = "preflight"
        self.process = None
        self.last_write = 0
        if not self.plan_path.exists():
            atomic(self.plan_path, dict(start=self.started, deadline=self.deadline, attach=self.attached,
                    signature=self.signature, identity=self.identity, target=self.target, epochs=2,
                    family="joint", trials_per_task=5, tasks=40, seed=42))

    def status(self, stage=None, **extra):
        now = time.time()
        if not stage and now - self.last_write < 120:
            return
        self.last_write = now
        if stage:
            self.stage = stage
        state = dict(stage=self.stage, as_of=utc(now), started=utc(self.started), deadline=utc(self.deadline),
                     elapsed_hours=round((now-self.started)/3600, 3),
                     remaining_budget_hours=round(max(0, self.deadline-now)/3600, 3),
                     training=recent(self.metrics, self.target), router_shards=len(list((self.router/"shards").glob("*.pt"))),
                     completed_tasks=len(list(self.eval.glob("libero_*/task*.json"))), **extra)
        state["completed_episodes"] = state["completed_tasks"] * 5
        atomic(self.root / "status.json", state)
        if stage:
            print(utc(now), json.dumps(state, ensure_ascii=False), flush=True)

    def check_budget(self):
        # Leave time for checkpoint protection, process release and a partial paired report.
        if time.time() >= self.deadline - 120:
            raise TimeoutError("10-hour iteration budget reached")
        self.status()

    def launch(self, stage, command, devices="", *, env=None):
        self.status(stage)
        self.check_budget()
        child_env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices)
        child_env.update(env or {})
        with (self.logs / f"{stage}.log").open("a") as stream:
            print(utc(time.time()), json.dumps(command), file=stream, flush=True)
            child = subprocess.Popen(command, env=child_env, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            self.process = child
            try:
                while child.poll() is None:
                    self.check_budget()
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait(timeout=30)
                self.process = None
            if child.returncode:
                raise RuntimeError(f"{stage} failed with exit {child.returncode}, see {stream.name}")

    def stop_attached(self):
        if not self.attached or not Path(f"/proc/{self.attached}").exists():
            return
        if trainer_signature(self.attached, TRAIN_CONFIG) != self.signature:
            raise RuntimeError("PID or trainer changed, refusing to signal it")
        print(utc(time.time()), "Stopping verified original launcher", self.attached, flush=True)
        os.kill(self.attached, signal.SIGTERM)
        for _ in range(360):
            if not Path(f"/proc/{self.attached}").exists():
                break
            time.sleep(.5)
        else:
            raise RuntimeError("Training launcher did not release")
        for _ in range(30):
            exit_file = STUDY / "wam_train.exit"
            if exit_file.is_file() and exit_file.read_text().strip():
                exit_file.rename(self.logs / "wam_train.paused.exit")
                break
            time.sleep(.5)
        (STUDY / "train.stage").write_text("paused after interim checkpoint\n")

    def follow(self):
        self.status("following_stage1")
        inode = None
        while True:
            self.check_budget()
            if self.live.exists() and self.live.stat().st_ino != inode:
                inode = self.live.stat().st_ino
                step, _ = validate_checkpoint(self.live, self.identity, self.target, self.per_epoch)
                print(utc(time.time()), "Validated checkpoint", step, flush=True)
                if step == self.per_epoch or step == self.target:
                    link = self.weights / f"resume_{step}.pt"
                    if not link.exists():
                        os.link(self.live, link)
                    if not os.path.samefile(link, self.live):
                        raise RuntimeError("Conflicting checkpoint link")
                if step == self.target:
                    self.stop_attached()
                    return
            if not Path(f"/proc/{self.attached}").exists():
                # A failed capture or NCCL initialization can leave a usable
                # checkpoint. Never retry a deliberate user stop or a live job.
                text = (STUDY / "train32.log").read_text().split("training cutover")[-1]
                if not any(t in text for t in ("RuntimeError:", "AcceleratorError:", "DistBackendError:",
                                                "CUDA error:", "OutOfMemoryError:", "Watchdog caught")):
                    raise RuntimeError("Original training exited before reaching epoch two")
                for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
                    try:
                        if cmdline.stat().st_uid != os.getuid() or (cmdline.parent / "cwd").resolve() != ROOT:
                            continue
                        if b"loopskip.wam.train" in cmdline.read_bytes().split(b"\0"):
                            raise RuntimeError("Another training rank is still live")
                    except (FileNotFoundError, PermissionError, ProcessLookupError):
                        continue
                validate_checkpoint(self.live, self.identity, self.target, self.per_epoch)
                self.run_stage1(retry=True)
                return
            time.sleep(.4)

    def run_stage1(self, retry=False):
        cmd = ["bash", "-ec", 'chosen=$(python scripts/wam_libero/training_gpus.py)\n'
               'test -n "$chosen"\nexport CUDA_VISIBLE_DEVICES="$chosen"\n'
               'exec torchrun --standalone --nproc_per_node=4 '
               '-m loopskip.wam.train --config "$1" --stop-after-epoch 2 "${@:2}"', "_", str(self.train_path)]
        if self.live.exists():
            cmd.append("--resume")
        options = {"GPUS": "4"}
        if retry:
            options.update(WAM_TEACHER_GRAPH="0", WAM_COMPACT_KV="0", WAM_PREFETCH="0")
        self.launch("stage1_retry" if retry else "stage1", cmd, "0,1,2,3", env=options)
        step, _ = validate_checkpoint(self.live, self.identity, self.target, self.per_epoch)
        if step != self.target:
            raise RuntimeError("Incorrect early stop")
        os.link(self.live, self.pinned)

    def run(self):
        self.check_budget()
        if self.pinned.exists():
            validate_checkpoint(self.pinned, self.identity, self.target, self.per_epoch)
            self.stop_attached()
        elif self.attached:
            self.follow()
        else:
            self.run_stage1()
        cmd = [PYTHON, "scripts/wam_libero/export_interim.py", "--config", str(self.train_path),
               "--resume", str(self.pinned), "--out", str(self.snapshot), "--update", str(self.target)]
        if self.identity:
            cmd.extend(["--source-identity", self.identity])
        self.launch("export", cmd)
        self.launch("joint", [PYTHON, "-m", "loopskip.wam.stage2", "--config", str(self.route_path),
                     "--operation", "both", "--family", "joint", "--pending"], "4")
        if not (self.router / "joint.pt").is_file():
            raise RuntimeError("Joint fit did not create a checkpoint")
        self.launch("evaluation", ["bash", "-ec", 'source scripts/wam_libero/harness_env.sh\nexec "$@"',
                    "_", EASY, "-m", "loopskip.wam.eval_libero", "--checkpoint", str(self.snapshot),
                    "--dataset-stats", str(Path(self.cfg["data"]) / "dataset_stats.json"),
                    "--text-cache", str(Path(self.cfg["data"]) / "text"), "--router", str(self.router / "joint.pt"),
                    "--mode", "router", "--video-mode", "auto", "--steps", "2", "--epsilon", "0.08", "0.16",
                    "--gpus", "4,5", "--trials", "5", "--seed", "42", "--tag", "epoch2_joint_balanced_n2",
                    "--out", str(self.eval)], "4,5", env={"WAM_HARNESS_RECORDINGS":str(self.logs / "harness"),
                                                        "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
        self.launch("paired", self.report_command())
        self.status("complete")

    def report_command(self):
        return [PYTHON, "scripts/wam_libero/paired_iteration.py", "--run", str(self.eval),
                "--out", str(self.root / "report"), "--trials", "5"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--attach", type=int, help="Exact running 32/10 torchrun PID")
    p.add_argument("--identity")
    p.add_argument("--started", type=int, help="UTC epoch seconds when the attached training run started")
    p.add_argument("--check", action="store_true", help="Validate configuration and an existing checkpoint without launching")
    args = p.parse_args()
    it = Iteration(args)
    if args.check:
        if it.live.is_file():
            print("checkpoint", validate_checkpoint(it.live, it.identity, it.target, it.per_epoch))
        print("target",it.target,"deadline",utc(it.deadline))
        return
    try:
        it.run()
    except Exception as exc:
        if isinstance(exc, TimeoutError) and it.stage in ("following_stage1", "preflight"):
            it.stop_attached()
        it.status("budget_expired" if isinstance(exc, TimeoutError) else "failed", error=str(exc))
        if any(it.eval.glob("libero_*/task*.json")):
            subprocess.run([*it.report_command(), "--partial"], check=False, timeout=45)
        raise


if __name__ == "__main__":
    main()
