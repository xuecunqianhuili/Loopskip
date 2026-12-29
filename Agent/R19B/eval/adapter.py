"""Use the R13B native workers without launching an R13 controller or editing its tree."""
import os
from pathlib import Path
import sys
import time
import math
from eval19 import A13, BROOT, OLD, REPO, digest, read, signed, require, sha, write
from common13 import sig


def files():
    paths = [BROOT / "src/eval19.py", BROOT / "env.sh"]
    paths += [BROOT / "eval" / name for name in ("adapter.py", "dispatch.py", "child.py", "gr1_protocol.py")]
    return {str(path.relative_to(REPO)): sha(path) for path in paths}


def receipt(x, q, check):
    trainer = (OLD if x.short else BROOT) / x.domain
    checks = trainer / "checks"
    step = 10850 if x.short else read(checks / "lr.json")["final"]
    require(step == (10850 if x.short else (142386 if x.twin else 141096)), "epoch count")
    ck = trainer / "checkpoints" / f"update_{step:05d}.pt"
    model = trainer / "weights" / f"{x.model}_merged.pt"
    m = read(checks / "merge.json")
    stats = q.L.EXPECTED[str(q.STATS.relative_to(A13 / "weights"))]
    require(read(OLD / x.domain / "checks/G4.json")["status"] == "PASS" and
            m["status"] == "PASS" and m["step"] == step and m["bench"] == x.domain and
            m["K"] == 4 and m["N"] == 2 and m["stats_sha256"] == stats and
            sha(model.parent / "dataset_stats.json") == stats == sha(q.STATS) and
            m["matrices"] == sha(checks / "matrices.json") and m["comparison"] == sha(checks / "comparison.json"),
            "terminal EMA receipt or normalization mismatch")
    if check:
        require(m["checkpoint"] == sha(ck) and m["sha256"] == sha(model), "endpoint integrity")
    return dict(candidate="F", weights=str(model), checkpoint_sha256=m["sha256"], stats_sha256=stats)


def check_latency(row, trial, dev, proof, model):
    """Same 20 + 100 native vs graph test, with F as the sole evaluated checkpoint."""
    require(row["input_sha256"] == trial["initial_obs"] and row["uuid"] == dev["uuid"] and
            row["B"] == 1 and set(row["models"]) == {"F"} and model["candidate"] == "F",
            "timing identity")
    native, graph = row["models"]["F"], row["accelerated"]
    for t in (native, graph):
        require(t["n"] == len(t["samples_ms"]) == 100 and t["warmup"] == 20 and
                all(math.isfinite(ms) and ms > 0 for ms in t["samples_ms"]) and
                t["command"] == proof["io"]["command"], "F timing or output mismatch")
    require(all(native[k] == v for k, v in model.items()) and
            set(native["replay_ms"]) == {"cached_prompt", "uncached_prompt"}, "timed model")
    for stage in native["replay_ms"].values():
        require({"input", "state_normalize", "state_condition", "text", "vae", "visual", "action_0",
                 "action_1", "solve_0", "solve_1", "postprocess"} <= set(stage), "timing component")
    from backend_lock import backend
    require(graph["total_launches"] == graph["total_requests"] == 121 and graph["candidate"] == "F"
            and graph["backend"] == sig(backend()), "F graph replay count")


def bind(x, *, archive=False, check=True):
    """Bind imported functions in this private Python process, with distinct signed deployment evidence."""
    location = x.old / "eval_lease" if x.twin else OLD / "shared/eval"
    sys.path[:0] = [str(location), str(REPO / "third_git/LoopedWAM/src"), str(REPO / "third_git/LoopedWAM")]
    os.environ["D"] = str(x.old)
    import protocol as q
    require(q.D == x.old and q.BENCH == x.domain and q.HERE == location, "R13 source mismatch")
    original = q.protocol()
    old_manifest = signed(x.old / "plans/eval" / x.old_sid / "manifest.json")
    require(digest(old_manifest) == x.old_sid and digest(original) == digest(old_manifest["protocol"]),
            "historical deployment signature changed")
    require(original["N"] == 2 and original["H"] == 32 and original["E"] == q.E, "action horizon")
    if archive:
        import metrics as metrics
        return q, metrics
    d = x.d
    legacy = x.twin and x.short and (d / "run/adopt.json").exists()
    os.environ["D"] = str(d)
    q.D, q.P, q.R, q.C = d, d / "plans", d / "run", d / "checks"
    q.CHECKS, q.LOG = q.C / "eval", d / "logs/eval"
    model = receipt(x, q, check)
    if x.short:
        require(model == old_manifest["model"], "F10850 model changed")
    original_receipt = q.receipt

    def model_receipt(candidate, check=True):
        if candidate == "E" and legacy and not check:
            # Historical timing receipts contain E hashes. No E execution is enabled.
            return original_receipt("E", check=False)
        require(candidate == "F", "only terminal F execution is supported")
        return receipt(x, q, True) if check else model

    q.receipt = model_receipt
    current = dict(original)
    if not legacy:
        current.update(deployment={**current["deployment"], **files()},
                       timing_order="F-only native and graph B1, same device and inputs, 20 warmups, 100 samples")
    if not x.twin:
        from gr1_protocol import validate
        cfg, _ = validate(x.handoff)
        lock = read(x.lockfile)
        require(cfg["reference_backend"] == q.backend() and lock["status"] == "READY" and
                lock["handoff_sha256"] == sha(x.handoff) and lock["version"] == cfg["version"]
                and lock["cold_sha256"] == sha(lock["cold_proof"]), "unlocked GR1 renderer")
        # Record only the simulator files actually used. R13B's old entry is excluded.
        for name in ("sim_entry.py", "sim_env.sh"):
            current["deployment"].pop(str((location / name).relative_to(REPO)))
        pins = list(cfg["render_code"].values()) + [cfg["environment"]["launch"]]
        current["deployment"].update({str(Path(i["path"]).relative_to(REPO)): i["sha256"] for i in pins})
        current.update(renderer=cfg["renderer"], version=cfg["version"], handoff_sha256=sha(x.handoff),
                       reset_sha256=cfg["reset_manifest"]["sha256"], protocol_digest_r13=cfg["protocol_digest_r13"])
    q.protocol = lambda: current
    import metrics as metrics
    if not legacy:
        metrics.check_latency = check_latency
    return q, metrics


def f_latency(service, fast, route, obs, text):
    import numpy as np
    import torch
    src = fast.source
    require(route == "C" and src.model_receipt["candidate"] == "F", "F full-depth timing only")
    def native():
        return service.native_call(service.B, src.base, obs, text)
    def command(out):
        return service.policy.io_summary(service.B, obs, text, out)["command"]
    target = command(native())
    samples = {"native": [], "graph": []}
    for i in range(120):
        for key in (("native", "graph") if i % 2 == 0 else ("graph", "native")):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            out = native() if key == "native" else fast.predict("C", obs, text, timed=True)[0]
            torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - start) * 1e-6
            require(command(out) == target, f"F timing output drift at {i}")
            if i >= 20:
                samples[key].append(ms)
    replay = {}
    for cold in (False, True):
        result, parts = service.replay(src, obs, text, cold)
        require(command(result) == target, "F instrumented replay changed command")
        replay["uncached_prompt" if cold else "cached_prompt"] = parts
    def stats(ms):
        return dict(n=len(ms), warmup=20, samples_ms=ms, mean_ms=float(np.mean(ms)), p50_ms=float(np.median(ms)),
                    p95_ms=float(np.percentile(ms, 95)), command=target)
    return dict(models={"F": dict(**src.model_receipt, **stats(samples["native"]), replay_ms=replay)},
                accelerated=dict(**stats(samples["graph"]), candidate="F", backend=sig(service.backend()),
                                 total_launches=fast.route.count, total_requests=fast.dispatched),
                input_sha256=service.worker.describe(service.B, obs), text_sha256=service.sha_text(text),
                uuid=os.environ["CUDA_VISIBLE_DEVICES"], entry="official", B=1)


def worker(x, job):
    q, metrics = bind(x, check=False)
    sid = job["sid"]
    require(signed(q.plan(sid) / "adapter.json")["files"] == files(), "worker code changed")
    require(signed(q.plan(sid) / "manifest.json")["model"]["candidate"] == "F", "wrong model")
    import service
    service.ensure_parent()
    if x.twin:
        # The inherited TimedStep also times E. Use the same F endpoint directly.
        def only_f(manifest, cell):
            return service.Accelerated(service.Endpoint(manifest["model"]), audit=True, formal=False, cell=cell)
        service.TimedStep = only_f
    service.latency = lambda *args: f_latency(service, *args)
    if not x.twin:
        from gr1_protocol import validate
        _, api = validate(x.handoff)
        # Keep the A-supplied private runtime in D for its unmodified simulator.
        os.environ["D"] = os.environ["OUT"]
    seal = q.L.seal
    source = signed(q.plan(sid) / "adapter.json")
    def checked(p, data):
        if not x.twin and data.get("kind") in ("step0", "cold"):
            # Make the raw audit durable before publishing the corresponding cold record.
            target = q.render(sid, job["device"], job["cell"], job["rep"])
            local = Path(os.environ["OUT"]) / "checks/render"
            expected = {f"{i:04d}.json" for i in range(0, data.get("steps", 1), q.E)}
            require({f.name for f in local.glob("*.json")} == expected, "raw audit count mismatch")
            for name in sorted(expected):
                seal(target / name, signed(local / name))
        if job["kind"] == "full" and "kind" not in data:
            if x.twin and x.short:
                from eval19 import controllers
                if controllers(x.domain):
                    raise BlockingIOError("R13 controller resumed, yielding before first policy request")
            if not x.twin:
                api.check_scene(p.stem, data)
            if not x.short:
                origin = Path(source["source"]) / "plans/eval" / source["source_sid"] / "full" / p.name
                require(digest(signed(origin)) == digest(data), "changed signed F10850 scene " + p.name)
        return seal(p, data)
    q.L.seal = checked
    service.main(job)
