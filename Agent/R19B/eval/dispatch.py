"""One B shard under the outer supervisor. All persistent writes are private to R19B."""
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from adapter import bind, files
from eval19 import (OLD, BROOT, A19, A13, signed, sid_of, controllers, read, write, maybe, require,
                    coverage, stamp, canonical, digest, sha)
from common13 import sig
from base19 import inventory, log


def verify(x):
    """No GPU calls. The R13B report function itself writes into the origin, so use collect."""
    archived = x.short and not x.sid
    q, m = bind(x, archive=archived)
    sid = x.old_sid if archived else x.sid
    require(sid is not None, "no signed F run")
    model = q.validate(sid)["model"]
    require(model["candidate"] == "F", "wrong archive")
    count = coverage(q.D, sid, x.n, x.cells)
    if count < x.total:
        from stats19 import scan
        rows, _, _ = scan(x.domain, q.D, sid, use_cache=False)
        if rows:
            m.verified_cards(sid)
        result = dict(status="PARTIAL", time=stamp(), sig=sid, root=str(q.D), n=len(rows),
                      controller_pids=controllers(x.domain), model=model, expected=x.total)
    else:
        rows, folder = m.collect(sid)
        report = read(folder / "report.json")
        scores = m.summarize(rows)
        require(report["status"] == "COMPLETE" and report["sig"] == sid and
                report["model"] == model and len(rows) == report["n"] == x.total and
                sig(rows) == report["records_digest"] and all(
                    scores[k]["successes"] == report["per_condition"][k]["successes"] and
                    scores[k]["n"] == report["per_condition"][k]["n"] for k in scores), "archive totals")
        result = dict(status="PASS", time=stamp(), sig=sid, model=model, n=len(rows),
                      root=str(q.D), records_digest=sig(rows), successes=sum(v["success"] for v in rows.values()),
                      report=str(folder / "report.json"), report_sha256=sha(folder / "report.json"),
                      protocol_digest=digest(q.protocol()))
    if x.twin:
        result["A_comparison"] = x.twin_agreement()
    elif archived:
        from gr1_protocol import validate
        if maybe(x.handoff, {}).get("status") == "READY":
            cfg, api = validate(x.handoff)
            result.update(version=cfg["version"], handoff_sha256=sha(x.handoff),
                          excluded=sid in cfg["incompatible_signatures"], signed_resets=len(api.registry()),
                          cold_replay_pending=not x.lockfile.exists())
    else:
        from gr1_protocol import scenes
        result["scenes"] = scenes(x, sid)
    write(x.archive if archived else x.d / "verification.json", result)
    return result


def admit(x, gpu, minimum, exclusive):
    if x.short and controllers(x.domain):
        raise BlockingIOError("original F work resumed")
    rows = inventory()
    row = next(g for g in rows if g["id"] == gpu)
    lock = A19 / "control/gpu_locks" / (row["uuid"] + ".lock")
    fd = int(os.environ["R19B_GPU_LOCK_FD"])
    require(os.path.samefile(f"/proc/self/fd/{fd}", lock) and row["r19"] and
            "FLOCK" in Path(f"/proc/self/fdinfo/{fd}").read_text(), "GPU lease missing or stale")
    if row["r13"] or row["reserved"] or row["free_mib"] < minimum or row["jobs"]:
        raise BlockingIOError("device unavailable")
    if str(A13 / "src") not in sys.path:
        sys.path.insert(0, str(A13 / "src"))
    from nvjobs import own_usage
    if own_usage(row["uuid"], None):
        raise BlockingIOError("timing requires exclusive device" if exclusive else "occupied device")
    return row, fd


def initialize(x, q, manifest, sid, source):
    """Sideload only verified F10850 evidence. Never link a writable destination into a historical bank."""
    base = q.plan(sid)
    layout = q.full_rows()
    q.L.seal(base / "manifest.json", manifest)
    q.L.seal(base / "layout.json", layout)
    q.L.seal(base / "layout_sha.json", dict(sha256=digest(layout), episodes=len(layout)))
    q.L.seal(base / "sample.json", [r for r in layout if r["cell"] in q.SAMPLES and r["trial"] == 0])
    q.L.seal(base / "adapter.json", dict(files=files(), source=str(source) if source else None,
                                        model=x.model, source_sid=sid_of(source) if source else None,
                                        inherited_sig=x.old_sid if x.twin else None))
    bank = q.P / "eval" / digest(manifest["protocol"]) / "full"
    bank.mkdir(parents=True, exist_ok=True)
    link = base / "full"
    if not link.exists():
        link.symlink_to(bank, target_is_directory=True)
    require(link.resolve() == bank and bank.resolve().is_relative_to(x.d), "scene bank escapes B")
    if source:
        old_sid = sid_of(source)
        old = source / "plans/eval" / old_sid
        require(signed(old / "layout.json") == layout, "frozen layout changed")
        if x.short and (x.d / "run/adopt.json").exists():
            require(x.twin and sid == old_sid == x.old_sid, "new signature cannot absorb prior records")
            # Historical engineering receipts remain intact. No legacy executable is invoked.
            for orig in [old / "selftest", source / "checks/eval" / old_sid, source / "results" / old_sid / "C"]:
                for p in orig.rglob("*.json"):
                    if p.name.startswith("."):
                        continue
                    q.L.seal(x.d / p.relative_to(source), signed(p))
        previous = {}
        for row in layout:
            name = q.L.logid(row["cell"], row["trial"]) + ".json"
            path = old / "full" / name
            if not path.exists() and x.short:
                continue
            scene = signed(path)
            if x.twin:
                q.validate_scene(row, scene, previous.get(row["cell"]))
                previous[row["cell"]] = scene
            else:
                from gr1_protocol import validate
                validate(x.handoff)[1].check_scene(path.stem, scene)
            q.L.seal(bank / name, scene)
    if x.short and controllers(x.domain):
        raise BlockingIOError("original F owner resumed during import")
    write(x.d / "run/eval_F.json", dict(sig=sid), immutable=True)


def runtime(x, q, job, root):
    if x.twin:
        folder = x.d / "eval_lease"
        folder.mkdir(exist_ok=True)
        # Original simulation entry loads this exact module through $D/eval_lease.
        source = x.old / "eval_lease/native_twin.py"
        target = folder / "native_twin.py"
        if not target.exists():
            target.symlink_to(source)
        require(target.resolve() == source, "native Twin source alias")
        return q.simulator_env(root, job)
    from gr1_protocol import validate
    _, renderer = validate(x.handoff)
    env = renderer.prepare(root, job["device"])
    if job["kind"] != "full":
        # The launcher's audit hook allows only the current private runtime.
        # Copy the signed local audit into the cold ledger after process exit.
        env["R13_RENDER_AUDIT"] = str(root / "checks/render")
    return env


def process(x, q, job, fds):
    """One fresh process per invocation. No compiled graph can survive a model or shard change."""
    dev, sid = job["device"], job["sid"]
    exclusive = bool(job.get("timing"))
    job.update(lane=0, model=x.model, minimum=x.min_free - 1024, required_free_mib=x.min_free)
    started = time.monotonic()
    folder = q.LOG / sid
    folder.mkdir(parents=True, exist_ok=True)
    name = folder / f'gpu{dev["id"]}-{job["kind"]}-{job["cell"]}-{time.time_ns()}.log'
    with tempfile.TemporaryDirectory(dir=x.d / "tmp", prefix="eval-") as tmp:
        root = Path(tmp)
        env = runtime(x, q, job, root)
        env.update(PYTHONHASHSEED="0", PYTHONUNBUFFERED="1",
                   PYTHONPATH=os.pathsep.join([str(BROOT/"src"), str(OLD/"shared/src"),
                      str(q.OFF / "src"),str(q.OFF)]))
        row, _ = admit(x, dev["id"], x.min_free, exclusive)
        require(row["uuid"] == dev["uuid"] == env["CUDA_VISIBLE_DEVICES"], "physical UUID changed")
        job["admission_free_mib"] = row["free_mib"]
        with name.open("x") as audit:
            print(canonical(job), file=audit, flush=True)
            p = subprocess.Popen([sys.executable, "-B", "-u", str(BROOT / "eval/child.py"), canonical(job)],
                    cwd=root, env=env, stdout=audit, stderr=subprocess.STDOUT, pass_fds=fds,
                    stdin=subprocess.DEVNULL, start_new_session=True)
            write(x.d / "run/eval.json", dict(stage="RUNNING", time=stamp(), pid=os.getpid(), child_pid=p.pid, sig=sid,
                                               log=str(name), **job))
            polluted = False
            peak = 0
            while p.poll() is None:
                try:
                    from nvjobs import own_usage
                    own = own_usage(dev["uuid"], p.pid)
                    peak = max(peak, sum(own.values()))
                    all_pids = own_usage(dev["uuid"], None)
                    foreign = []
                    for pid in all_pids:
                        try:
                            if os.getpgid(pid) != p.pid:
                                foreign.append(pid)
                        except ProcessLookupError:
                            pass
                    polluted |= bool(exclusive and foreign)
                    log(name.with_suffix(".gpu.jsonl"), dict(time=stamp(), own=own, foreign=foreign))
                except Exception:
                    traceback.print_exc(file=audit)
                    polluted |= exclusive
                try:
                    p.wait(timeout=2 if exclusive else 12)
                except subprocess.TimeoutExpired:
                    pass
            rc = p.wait()
        info = dict(**job, log=str(name), worker_pid=p.pid, finished=stamp(), rc=rc, polluted=polluted,
                    elapsed_s=time.monotonic()-started, peak_mib=peak)
        log(folder / "services.jsonl", info)
        if polluted:
            artifact = q.artifact(job)
            if artifact.exists():
                dst = q.gate(sid, dev) / "untimed" / str(time.time_ns())
                dst.mkdir(parents=True)
                artifact.rename(dst / artifact.name)
            raise BlockingIOError("foreign process during B1 timing, discarded timing")
        if rc != (86 if job.get("interrupt") else 0):
            tail = name.read_text(errors="replace")[-5000:]
            if any(s in tail.lower() for s in ("drift", "mismatch", "changed signed", "first difference",
                      "changed initial", "initial state changed", "initial fp32 frame", "wrong native",
                      "changed command", "instrumented replay", "invalid saved", "step-0", "bad record")):
                raise ValueError(f"trajectory verification failure {name}\n{tail}")
            write(q.LOG / sid / "last_infrastructure.json", dict(**info, tail=tail))
            raise BlockingIOError(f"service rc={rc}, preserved identity, log {name}")
        if not x.twin and job["kind"] != "full" and not job.get("resume_probe"):
            evidence = q.render(sid, dev, job["cell"], job["rep"])
            for file in (root / "checks/render").glob("*.json"):
                q.L.seal(evidence / file.name, signed(file))
        signed(q.artifact(job))


def report(x, q, m, sid):
    """Only report F totals here. E pairing is handled by stats19 via the A handoff."""
    rows, folder = m.collect(sid)
    require(len(rows) == x.total, "wrong denominator")
    if not x.twin:
        from gr1_protocol import scenes
        verification = scenes(x, sid)
        require(verification["bound"] == x.total, "missing GR1 scenes")
        write(x.d / "checks/scene_comparison.json", verification)
    manifest = signed(q.plan(sid) / "manifest.json")
    out = dict(status="COMPLETE", sig=sid, records_digest=sig(rows), model=manifest["model"],
               acceleration=q.backend(), n=len(rows), per_condition=m.summarize(rows),
               successes=sum(v["success"] for v in rows.values()), compared_with=None)
    q.L.seal(folder / "absolute.json", out)
    write(folder / "report.json", out, immutable=True)
    return out


def run(x, gpu, lockfd):
    state = x.inspect()
    if state["state"] != "READY" or gpu not in state["allowed_gpus"] or state["required_gpu"] not in (None,gpu):
        raise BlockingIOError("no eligible shard or device")
    row, gpufd = admit(x, gpu, state["min_free_mib"], state["exclusive"])
    if x.twin and x.short and not x.sid and state["committed"]:
        if state["committed"] == x.total and (x.old / "results" / x.old_sid / "report.json").exists():
            return 0 if verify(x)["status"] == "PASS" else 65
        from stats19 import scan
        records, _, _ = scan(x.domain, x.old, x.old_sid, use_cache=False)
        require(len(records) == state["committed"], "R13 records advancing")
        write(x.d / "run/adopt.json", dict(sig=x.old_sid, count=len(records), digest=digest(records)),
              immutable=True)
    if not x.twin:
        from gr1_protocol import validate, cold
        doc, renderer = validate(x.handoff)
        dev = next(d for d in doc["approved_devices"] if d["id"] == gpu)
        require(dev["uuid"] == row["uuid"], "approved UUID changed")
        try:
            cold(x, dev)
        except ValueError as exc:
            write(x.base / "renderer_drift.json", dict(handoff_sha256=sha(x.handoff), time=stamp(),
                    reason=str(exc), device=dev, traceback=traceback.format_exc()))
            raise
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            evidence = sorted((x.base / "cold").glob("**/replay.log"), key=lambda p: p.stat().st_mtime_ns)
            text = evidence[-1].read_text(errors="replace")[-5000:] if evidence else ""
            if any(s in text.lower() for s in ("mismatch", "changed", "drift", "unexpected render target")):
                write(x.base / "renderer_drift.json", dict(handoff_sha256=sha(x.handoff), time=stamp(),
                        reason=str(exc), device=dev, tail=text))
                raise
            write(x.d / "run/eval.json", dict(stage="INFRASTRUCTURE", time=stamp(), reason=str(exc), tail=text))
            raise BlockingIOError("cold process infrastructure failure") from exc
        if state["phase"] == "GR1_COLD_REPLAY":
            return 0
    q, m = bind(x)
    import run as native
    devices = native.render_map()
    require(gpu in devices and devices[gpu]["uuid"] == row["uuid"], "renderer mapping")
    device = devices[gpu]
    if not x.twin:
        require(device == dev, "unapproved rendering map")
    manifest = dict(protocol=q.protocol(), model=q.receipt("F", False))
    sid = digest(manifest)
    if x.sid:
        require(x.sid == sid, "signed deployment changed")
    else:
        subprocess.run([str(A13 / "env" / q.B / "bin/python"), "-B", str(q.HERE / "check_runtime.py")],
                env=dict(os.environ, PYTHONPATH="", CUDA_VISIBLE_DEVICES=""), check=True)
        q.inspect13.validated(q.B)
        q.inspect13.check_wan()
        source = (x.old if x.twin else None) if x.short else Path(state["short_root"])
        initialize(x, q, manifest, sid, source)
    require(signed(q.plan(sid) / "adapter.json")["files"] == files(), "adapter hash mismatch")
    require(q.validate(sid, check=False)["model"]["candidate"] == "F", "invalid run")
    folder = q.root("cold", sid)
    primary_file = folder / "primary.json"
    if not primary_file.exists():
        admit(x, gpu, x.min_free, True)
        q.L.seal(primary_file, device)
    primary = signed(primary_file)
    if not (q.gate(sid, primary) / "gate.json").exists() and primary != device:
        raise BlockingIOError("incomplete primary gate")
    try:
        if not x.twin:
            from gr1_protocol import scenes
            write(x.d / "checks/scene_comparison.json", scenes(x, sid))
        if not (q.gate(sid, device) / "gate.json").exists():
            while (job := native.next_gate(sid, device, primary)) is not None:
                process(x, q, job, (gpufd, lockfd))
            m.verify_card(sid, device, primary, True)
            cards = m.verified_cards(sid)
            write(x.d / "checks/eval_gate.json", dict(status="PASS", sig=sid, candidate="F",
                  primary=primary, qualified=sorted(cards), acceleration=q.backend(),
                  speed=cards[primary["uuid"]]["speed"], scored=False, evidence=str(folder)))
        cards = m.verified_cards(sid)
        require(cards[device["uuid"]]["device"] == device, "missing cross-device replay")
        done, count = native.progress(sid)
        if count < x.total:
            worker, cell = native.choose_work(q.shards(), done, set())
            process(x, q, dict(sid=sid, device=device, cell=cell, worker=worker, kind="full", rep=None),
                    (gpufd, lockfd))
        _, count = native.progress(sid)
        if count == x.total:
            report(x, q, m, sid)
        write(x.d / "run/eval.json", dict(stage="COMPLETE" if count == x.total else "SHARD_COMPLETE",
              time=stamp(), sig=sid, committed=count, expected=x.total))
        return 0
    except BlockingIOError as exc:
        write(x.d / "run/eval.json", dict(stage="INFRASTRUCTURE", reason=str(exc), time=stamp(), sig=sid))
        raise
    except (ValueError, m.Drift) as exc:
        q.L.seal(folder / "drift.json", dict(reason=str(exc), time=stamp(), sig=sid,
                                               traceback=traceback.format_exc()))
        raise
