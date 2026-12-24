"""R04 Stage 2. One UUID per label worker, immutable binding, original single-device Joint fit."""
import argparse
import ctypes
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

import torch
import yaml
from torch.optim.optimizer import register_optimizer_step_pre_hook

from common import HERE, check, read, sha, write_json
from extract import extract_oracle_shards
from verify import TOTAL, audit, check_ema, check_fit, check_shard, protocol, schedule, stage2

START = datetime.now(timezone.utc).isoformat()
ATTEMPT = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
LOG = HERE / "logs"
SHARDS = HERE / "shards"
BINDING = HERE / "binding.json"
DONE = HERE / "verified.json"
CONFIG = HERE / "stage2.yaml"
STATUS = HERE / "status.json"
TRAIN = HERE / "joint_train.jsonl"
GRAD = HERE / "gradients.jsonl"


def utc():
    return datetime.now(timezone.utc).isoformat()


def status(stage, **other):
    data = dict(stage=stage, started_utc=START, phase_started_utc=utc(), controller_pid=os.getpid(),
                pids=other.pop("stage_pids", []), total_shards=53, total_epochs=15, **other)
    write_json(STATUS, data)
    with (LOG / "events.jsonl").open("a") as stream:
        print(json.dumps(data), file=stream)
    print(json.dumps(data), flush=True)


def cuda_setup(stage):
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    check(torch.cuda.device_count() == 1, "Each worker must have exactly one GPU")
    torch.cuda.set_device(0)
    lib = ctypes.CDLL("libcuda.so.1")
    pci = ctypes.create_string_buffer(32)
    dev = ctypes.c_int()
    check(lib.cuDeviceGet(ctypes.byref(dev), 0) == lib.cuDeviceGetPCIBusId(pci, 32, dev) == 0, "PCI mapping")
    address = pci.value.decode().lower()
    check(uuid in (Path("/proc/driver/nvidia/gpus") / address / "information").read_text(), "Wrong GPU UUID")
    free, total = torch.cuda.mem_get_info()
    ceiling = (28 if stage == "extract" else 8) * 2**30
    torch.cuda.set_per_process_memory_fraction(min(1., ceiling / total), device=0)
    print(json.dumps(dict(stage=stage, uuid=uuid, pci=address, free=free, total=total, limit=ceiling)))
    return torch.device("cuda")


def fit(cfg, device):
    # Original optimizer, loss, seed, shuffle and model selection. Observe the gradients before each update.
    with GRAD.open("x") as stream:
        count = 0

        def monitor(optimizer, args, kwargs):
            nonlocal count
            gradients = [p.grad.detach() for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
            norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients))).item()
            check(math.isfinite(norm), f"Nonfinite Stage 2 gradient at update {count+1}")
            count += 1
            print(json.dumps(dict(update=count, grad_norm=norm)), file=stream)
            if count % 32 == 0:
                stream.flush()

        handle = register_optimizer_step_pre_hook(monitor)
        try:
            stage2.fit_router_and_gate(dict(cfg, operation="fit"), "joint", device)
        finally:
            handle.remove()
    return dict(updates=count)


def worker(jobpath):
    job = read(jobpath)
    check(job["binding"] == sha(BINDING) and job["uuid"] == os.environ["CUDA_VISIBLE_DEVICES"], "Worker binding")
    cfg = yaml.safe_load(CONFIG.read_text())
    check(cfg == read(BINDING)["config"], "Worker config")
    device = cuda_setup(job["stage"])
    start = time.monotonic()
    if job["stage"] == "extract":
        result = extract_oracle_shards(dict(cfg, operation="extract"), device, set(job["files"]), job["binding"])
    else:
        check(job["stage"] == "fit", "Invalid stage")
        result = fit(cfg, device)
    result.update(duration_s=time.monotonic()-start, peak_cuda_allocated=torch.cuda.max_memory_allocated(),
                  peak_cuda_reserved=torch.cuda.max_memory_reserved(), gpu_uuid=job["uuid"], completed_utc=utc())
    write_json(jobpath.with_suffix(".result.json"), result)


def group_jobs(files, plan, uuids):
    jobs = {u: [] for u in uuids}
    work = {u: 0 for u in uuids}
    for name in sorted(files, key=lambda n: -len(plan[n])):
        gpu = min(work, key=work.get)
        jobs[gpu].append(name)
        work[gpu] += len(plan[name])
    return {u: v for u, v in jobs.items() if v}


def run_jobs(stage, jobs, lock):
    processes = []
    try:
        for i, (uuid, names) in enumerate(jobs.items()):
            path = LOG / f"{ATTEMPT}_{stage}_{i}.json"
            write_json(path, dict(stage=stage, uuid=uuid, files=names, binding=sha(BINDING)))
            with path.with_suffix(".log").open("x") as output:
                proc = subprocess.Popen([sys.executable, "-u", __file__, "--worker", str(path)],
                                        stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),),
                                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))
            processes.append((path, proc))
        status(stage, workers={str(p.pid): str(path) for path,p in processes}, stage_pids=[p.pid for _,p in processes])
        failed = [str(path.with_suffix(".log")) for path, p in processes if p.wait() != 0]
        check(not failed, f"Failed {stage} worker(s), see {failed}")
        return [read(path.with_suffix(".result.json")) for path,_ in processes]
    finally:
        for _, p in processes:
            if p.poll() is None:
                p.terminate()
                p.wait()


def saved_shard(name, binding, rows):
    path = SHARDS / name
    meta = path.with_suffix(".json")
    if not meta.exists() or not path.exists():
        return False
    info = read(meta)
    check(info["binding_sha256"] == binding, f"Wrong provenance {name}")
    return info["rows"] == rows and info["sha256"] == sha(path)


def freeze(cfg, identity, index_hashes, info):
    binding = dict(config=cfg, identity=identity, checkpoint_sha256=sha(Path(cfg["checkpoint"])),
                   window_index_sha256=index_hashes, protocol=info)
    if BINDING.exists():
        check(read(BINDING) == binding, "Existing labels belong to another model, code or config")
    else:
        check(not any(SHARDS.glob("*.pt")) and not (HERE / "joint.pt").exists(), "Unidentified prior artifacts")
        write_json(BINDING, binding)
    if CONFIG.exists():
        check(yaml.safe_load(CONFIG.read_text()) == cfg, "Different configuration")
    else:
        tmp = CONFIG.with_suffix(".tmp")
        tmp.write_text(yaml.safe_dump(cfg, sort_keys=False))
        tmp.replace(CONFIG)
    return sha(BINDING)


def main(path, uuids, lock):
    begin = time.monotonic()
    status("checking", gpu_uuids=uuids)
    allowed = {d["visible"] for d in read(HERE.parent / "raw/devices.json").values()}
    check(len(set(uuids)) == len(uuids) and set(uuids) <= allowed and uuids, "Pass unique verified GPU UUIDs")
    cfg, info = protocol()
    checkpoint = path.resolve(strict=True)
    cfg.update(checkpoint=str(checkpoint), output=str(HERE))
    identity = check_ema(checkpoint)
    template, plan, index_hashes = schedule(cfg)
    baseline = read(HERE / "audit05.json")
    check(index_hashes == baseline["window_index_sha256"], "05 split differs")
    binding = freeze(cfg, identity, index_hashes, info)
    expected = dict(**template, checkpoint=str(checkpoint), backbone_identity=identity,
                    extract_config=dict(cfg, operation="extract"))
    missing = [name for name, rows in plan.items() if not saved_shard(name, binding, len(rows))]
    if DONE.exists():
        done = read(DONE)
        check(not missing and done["binding_sha256"] == binding and
              read(HERE / "labels_manifest.json") == expected and
              check_fit(HERE, cfg, identity)["joint_sha256"] == done["joint_sha256"], "Completed output changed")
        status("complete", reused=True, joint=str(HERE / "joint.pt"))
        return
    t = time.monotonic()
    generated = []
    trace_path = HERE / "noise_stream.json"
    if missing or not trace_path.exists():
        # A controller interrupted between its last shard and its commit can replay
        # only the RNG stream (no assigned batches, no model forward) on one device.
        jobs = group_jobs(missing, plan, uuids) if missing else {uuids[0]: []}
        generated = run_jobs("extract", jobs, lock)
        check(sorted(f for r in generated for f in r["files"]) == sorted(missing), "Coverage mismatch")
        prefixes = generated[0]["prefixes"]
        for r in generated:
            check(r.pop("prefixes") == prefixes, "GPU noise streams disagree")
            check(r["identity"] == identity and r["validation_episodes"] == template["validation_episodes"],
                  "Extraction identity or validation split")
        write_json(trace_path, prefixes)
    prefixes = read(trace_path)
    extract_s = time.monotonic()-t
    status("checking_labels", completed_shards=len(plan))
    check(set(p.name for p in SHARDS.glob("*.pt")) == set(plan), "Unexpected or missing shards")
    for name, rows in plan.items():
        check(saved_shard(name, binding, len(rows)), f"Missing or invalid shard {name}")
        check(read((SHARDS / name).with_suffix(".json"))["rng_prefix"] == prefixes[name],
              f"Noise stream mismatch {name}")
        check_shard(SHARDS / name, rows)
    write_json(HERE / "labels_manifest.json", expected)
    # Stage 2 has no optimizer checkpoint. Retain interrupted files before a deterministic fresh fit.
    t = time.monotonic()
    complete = HERE / "fit_complete.json"
    if not complete.exists():
        for prev in (GRAD, TRAIN, HERE / "joint.pt"):
            if prev.exists():
                prev.rename(LOG / (ATTEMPT + "_interrupted_" + prev.name))
        result = run_jobs("fit", {uuids[0]: []}, lock)[0]
        write_json(complete, result)
    fit_s = time.monotonic()-t
    status("checking_router", completed_shards=len(plan))
    selected = check_fit(HERE, cfg, identity)
    gradients = [json.loads(x) for x in GRAD.read_text().splitlines()]
    updates = cfg["epochs"] * sum(math.ceil(len(plan[name]) / cfg["router_batch"])
                                  for name in template["files"]["train"])
    check(len(gradients) == read(complete)["updates"] == updates and
          all(r["update"] == i and math.isfinite(r["grad_norm"]) for i, r in enumerate(gradients, 1)),
          "Gradient log mismatch")
    check(sha(checkpoint) == read(BINDING)["checkpoint_sha256"], "EMA changed during Stage 2")
    check(selected["joint_sha256"] != baseline["joint_sha256"], "Unexpected identical router to epoch 2")
    write_json(DONE, dict(**selected, binding_sha256=binding, config_sha256=sha(CONFIG),
                          checkpoint=str(checkpoint), checkpoint_sha256=read(BINDING)["checkpoint_sha256"],
                          backbone_identity=identity, shard_count=len(plan), generated_shards=len(missing),
                          samples=TOTAL, updates=updates, max_gradient_norm=max(r["grad_norm"] for r in gradients),
                          started_utc=START, completed_utc=utc(), last_attempt_s=time.monotonic()-begin,
                          extract_s=extract_s, fit_s=fit_s, workers=generated, fit=read(complete)))
    status("complete", joint=str(HERE / "joint.pt"), sha256=selected["joint_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.audit:
        check(not os.environ.get("CUDA_VISIBLE_DEVICES"), "CPU audit only")
        result = audit()
        write_json(HERE / "audit05.json", result)
        print(json.dumps({k: result[k] for k in ("type", "shards", "samples", "best_epoch", "joint_sha256")}))
    elif args.checkpoint:
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        with (HERE / "control.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                main(args.checkpoint, devices, handle)
            except BaseException as exc:
                status("failed", error=repr(exc))
                raise
    else:
        parser.error("EMA checkpoint path required")
