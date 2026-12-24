"""R13A supervisor. No implicit full transitions or policy retries."""

from report13 import *
from inspect13 import validated, check_wan
from resources import devices, gpus, status
import argparse, sys, traceback, time, signal, fcntl, threading, concurrent.futures

shutdown = threading.Event()


class ResourceBusy(RuntimeError):
    pass


AUTH = OUT / "plans/authorized.json"


def lock(name):
    handle = (OUT / "tmp" / f"{name}.lock").open("a+")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def usage(b, kind):
    floor = (13000 if b == "gr1" else 17000) + (
        11000 if os.getenv("R13_NATIVE_T5") == "1" else 0
    )
    samples = OUT / "checks" / f"{b}_capacity.json"
    if samples.exists():
        cap = json.loads(samples.read_text())
        if (
            b == "twin"
            and cap.get("t5") == os.getenv("R13_NATIVE_T5", "0")
            and (OUT / "checks/twin_initial/verified.json").exists()
        ):
            # Original simulator-only cold peaks recorded in logs/twin_probe-*.csv. Pad by CUDA context and margin.
            return max(14800, int(cap["peak"] * 1.15) + 1600)
        if cap.get("t5") == os.getenv("R13_NATIVE_T5", "0") and cap.get("cold"):
            return max(8800, int(cap["peak"] * 1.15) + 1600)
    return floor


def available(g, minimum):
    return not g["protected"] and g["free_MiB"] >= minimum


def select(b, dev, requested):
    free = gpus()
    for row in sorted(free, key=lambda g: -g["free_MiB"]):
        if (requested is None or requested == row["id"]) and available(
            row, usage(b, "cold")
        ):
            return dev[row["id"]]
    raise RuntimeError(f"no eligible GPU for {b} now ({usage(b, 'cold')} MiB)")


def prepare(b, requested=None, bind=False):
    validated(b)
    check(
        (OUT / "checks" / f"{b}_runtime.json").is_file(),
        "unfinished simulator setup " + b,
    )
    subprocess.run(
        [
            "bash",
            "-c",
            f'source "$OUT/src/{b}_env.sh"; unset MUJOCO_EGL_DEVICE_ID; export CUDA_VISIBLE_DEVICES=""; exec "$OUT/env/{b}/bin/python" "$OUT/src/{b}_runtime.py"',
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    devices_now = devices()
    check([g["id"] for g in devices_now] == list(range(8)), "physical devices")
    check(
        all(g["egl" if b == "gr1" else "vk"] is not None for g in devices_now),
        "renderer binding",
    )
    atomic(OUT / "checks/devices.json", devices_now)
    config = dict(signature(b), devices=devices_now)
    sig = digest(config)
    primary = OUT / "plans" / b / sig
    binding = primary.parent / (sig + ".binding.json")
    frozen = primary / "sample.json"
    if frozen.exists():
        original = load(frozen)[0]["device"]["id"]
        selected = load(binding)["physical"] if binding.exists() else original
        if bind and requested is not None and requested != selected:
            select(b, devices_now, requested)
            selected = requested
            data = dict(base=sig, physical=selected, uuid=devices_now[selected]["uuid"])
            atomic(binding, dict(data=data, sha256=digest(data)))
        if selected != original:
            # The sample card is part of the new signed hardware record. Never migrate trials.
            config["devices"] = dict(fleet=devices_now, selftest=devices_now[selected])
            sig = digest(config)
            requested = selected
    base = OUT / "plans" / b / sig
    seal(base / "manifest.json", config)
    rows = layout(b, devices_now)
    seal(base / "layout.json", rows)
    if (base / "sample.json").exists():
        samples = load(base / "sample.json")
        device = samples[0]["device"]
        check(requested in [None, device["id"]], "fixed device already chosen")
    else:
        device = select(b, devices_now, requested)
        chosen = sample(b)
        samples = [
            dict(t, device=device, worker=0)
            for t in rows
            if t["cell"] in chosen and t["trial"] == 0
        ]
        seal(base / "sample.json", samples)
    return sig, device


def update_peak(b, peak, cold):
    p = OUT / "checks" / f"{b}_capacity.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    mode = os.getenv("R13_NATIVE_T5", "0")
    if prev.get("t5") == mode:
        peak = max(peak, prev.get("peak", 0))
    atomic(
        p,
        dict(
            peak=peak,
            cold=cold,
            t5=mode,
            units="MiB",
            source="NVML process group including graphics, lower bounded by allocator peak plus simulator allowance",
        ),
    )


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def launch(b, sig, dev, kind, indexes, route="all", rep=None):
    while not shutdown.is_set():
        try:
            return run_once(b, sig, dev, kind, indexes, route, rep)
        except ResourceBusy as exc:
            print(now(), "resource hold", exc, flush=True)
            status(stage="resource hold", **{b: str(exc)})
            shutdown.wait(90)
    raise KeyboardInterrupt


def run_once(b, sig, dev, kind, indexes, route, rep):
    physical = dev["id"]
    device_lock = lock("gpu" + str(physical))
    required = usage(b, kind)
    g = gpus()[physical]
    check(g["uuid"] == dev["uuid"], "device UUID mismatch")
    if not available(g, required):
        raise ResourceBusy(f"GPU {physical} needs {required} MiB and no R10/11 B1")
    from nvjobs import own_usage

    job = dict(
        bench=b,
        sig=sig,
        device=dev,
        kind=kind,
        cells=indexes,
        route=route,
        rep=rep,
        required=required,
    )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=dev["uuid"],
        MUJOCO_EGL_DEVICE_ID=str(dev["egl"]),
        R13_GPU=str(physical),
        R13_VK=str(dev["vk"]),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    if kind == "full":
        env["R13_FULL_SCENES"] = str(OUT / "plans" / b / sig / "full")
    if b == "gr1" and kind != "full":
        env["R13_RENDER_AUDIT"] = str(
            runroot(b, sig, kind) / "render" / f"{indexes[0]}-{route}-{rep}"
        )
    name = f"{kind}-{route}-{indexes[0]}-{rep}-{time.time_ns()}"
    path = OUT / "logs" / b / sig / (name + ".log")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(now(), job, "raw", path, flush=True)
    begin = time.monotonic()
    peak = 0
    with path.open("x") as file, path.with_suffix(".gpu.jsonl").open("x") as history:
        print(json.dumps(job), file=file, flush=True)
        proc = subprocess.Popen(
            [sys.executable, "-u", str(OUT / "src/worker.py"), json.dumps(job)],
            env=env,
            start_new_session=True,
            pass_fds=(device_lock.fileno(),),
            stdout=file,
            stderr=subprocess.STDOUT,
        )
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=6)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if shutdown.is_set():
                    raise KeyboardInterrupt
                current = gpus()[physical]
                current["process_mib"] = own_usage(dev["uuid"], proc.pid)
                peak = max(peak, sum(current["process_mib"].values()))
                from sm_usage import sample as sample_sm

                try:
                    current["process_sm"] = sample_sm(physical, proc.pid)
                except (OSError, subprocess.TimeoutExpired):
                    current["process_sm"] = {}
                print(
                    json.dumps(dict(beijing=now(), worker_pid=proc.pid, **current)),
                    file=history,
                    flush=True,
                )
                if current["free_MiB"] < 1536 or current["protected"]:
                    raise ResourceBusy(
                        "released GPU because co-tenant needs headroom or B1 precision job active"
                    )
        finally:
            stop(proc)
        if proc.returncode:
            tail = path.read_text(errors="replace")[-2400:]
            print(tail, flush=True)
            if any(
                x in tail
                for x in (
                    "changed signed input",
                    "cold first command vs reference",
                    "first difference at",
                )
            ):
                raise Drift(str(path) + " " + tail[-400:])
            raise RuntimeError(str(path) + " " + tail[-450:])
    wall = time.monotonic() - begin
    if kind != "full":
        root = runroot(b, sig, kind)
        path0 = (
            root / "step0" / f"{indexes[0]}.json"
            if kind == "step0"
            else rowfile(root, route, indexes[0], 0, rep)
        )
        peak = max(
            peak, load(path0)["peak_reserved_mib"] + (2300 if b == "gr1" else 6300)
        )
        update_peak(b, peak, kind == "cold")
    return wall


def selftest(b, sig, dev, step0_only=False):
    root = runroot(b, sig, "cold")
    for c in sample(b):
        path = root / "step0" / f"{c}.json"
        if path.exists():
            load(path)
            continue
        status(
            stage="step0",
            **{
                b: f"cell {c} GPU {dev['id']}",
                b + "_gate": "pending",
                b + "_signature": sig,
            },
            eta=None,
        )
        launch(b, sig, dev, "step0", [c])
    if step0_only:
        status(stage="Step-0", **{b: "Step-0 verified, cold starts pending"})
        return
    status(
        stage="cold",
        **{
            b: "Step-0 passed, B1 cold starts",
            b + "_gate": "Step-0 passed, B1 pending",
        },
        eta=None,
    )
    begin = time.monotonic()
    added = 0
    prefix = rowfile(root, "C", sample(b)[0], 0, 1)
    before = root / "interrupted.json"
    after = root / "resumed.json"
    if prefix.exists() and not before.exists():
        check(load(prefix)["sig"] == sig, "prefix mismatch")
        seal(before, dict(pid=os.getpid(), beijing=now(), hash=sha(prefix), sig=sig))
        os._exit(86)
    if before.exists():
        snap = load(before)
        check(
            sha(prefix) == snap["hash"] and load(prefix)["sig"] == sig,
            "resume prefix changed",
        )
        if not after.exists():
            check(snap["pid"] != os.getpid(), "resume process must be cold")
            seal(after, dict(pid=os.getpid(), beijing=now(), hash=sha(prefix), sig=sig))

    for r in ROUTES:
        for cell in sample(b):
            for rep in (1, 2):
                f = rowfile(root, r, cell, 0, rep)
                if f.exists():
                    saved = load(f)
                    check(
                        (
                            saved["sig"],
                            saved["route"],
                            saved["rep"],
                            saved["trial"]["cell"],
                        )
                        == (sig, r, rep, cell),
                        "cold identity",
                    )
                    continue
                launch(b, sig, dev, "cold", [cell], r, rep)
                if f == prefix and not before.exists():
                    seal(
                        before,
                        dict(pid=os.getpid(), beijing=now(), hash=sha(prefix), sig=sig),
                    )
                    print(
                        "Intentional interruption after the first signed cold trial",
                        flush=True,
                    )
                    os._exit(86)
                added += 1
                done = sum(len(list((root / r0).glob("*-cold*.json"))) for r0 in ROUTES)
                sec = (time.monotonic() - begin) / added
                status(
                    stage="cold",
                    **{b: f"B1 {done}/16"},
                    throughput=dict(
                        episodes_h=3600 / sec, scope=b + " engineering only"
                    ),
                    eta=dict(seconds=sec * (16 - done), scope=b + " cold"),
                )
            try:
                compare(root, r, cell)
            except Drift as exc:
                print("drift retained", exc, flush=True)
                status(**{b: "UNSTABLE, continuing engineering checks"})
    print(json.dumps(gate(b, sig, True)), flush=True)
    from evidence import summarize

    summarize(b, sig)
    status(stage="verified", **{b: "READY", b + "_gate": "READY"}, eta=None)


def full(b, sig, route):
    gate(b, sig)
    rows = load(OUT / "plans" / b / sig / "layout.json")
    root = runroot(b, sig, "full")
    result_keys(b, root, rows, route, partial=True)
    started = time.time()

    def run(w):
        shard = [r for r in rows if r["worker"] == w]
        remaining = sorted(
            {
                t["cell"]
                for t in shard
                if not rowfile(root, route, t["cell"], t["trial"]).exists()
            }
        )
        if remaining:
            launch(b, sig, shard[0]["device"], "full", remaining, route)

    from full_stats import snapshot, finalize

    stop_monitor = threading.Event()

    def progress():
        while not stop_monitor.wait(900):
            current, _ = snapshot(b, sig, route, root)
            rate = current["episodes_h"]
            left = TOTAL[b] - current["episodes"]
            status(
                stage="full",
                **{b: f"B1 {route} {current['episodes']}/{TOTAL[b]}"},
                throughput=current,
                eta=dict(scope=b + " " + route, seconds=3600 * left / rate)
                if rate
                else None,
            )

    status(stage="full", **{b: "B1 " + route}, throughput=None, eta=None)
    threading.Thread(target=progress, daemon=True).start()
    completed_before = len(list((root / route).glob("*.json")))
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            running = [pool.submit(run, w) for w in range(8)]
            try:
                for f in concurrent.futures.as_completed(running):
                    f.result()
            except BaseException:
                shutdown.set()
                raise
    finally:
        stop_monitor.set()
    result_keys(b, root, rows, route)
    elapsed = time.time() - started
    atomic(
        root / f"wall-{route}-{time.time_ns()}.json",
        dict(
            episodes=TOTAL[b] - completed_before,
            wall_s=elapsed,
            episodes_h=(TOTAL[b] - completed_before) * 3600 / elapsed,
        ),
    )
    report(b, sig)
    status(
        stage="full complete",
        **{b: route + " paired keys verified"},
        throughput=finalize(b, sig, route),
        eta=None,
    )


def shell(name, *args):
    subprocess.run(["bash", str(OUT / "src" / name), *args], check=True)


def setup(b):
    status(stage="setup", **{b: "isolated dependencies, assets, SHA256"})
    if b == "twin":
        shell("vulkan.sh")
    subprocess.run([sys.executable, "src/fetch.py", MODEL[b]], check=True)
    subprocess.run([sys.executable, "src/inspect13.py", b], check=True)
    shell(b + "_setup.sh")
    status(**{b: "setup complete"})


def entry():
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage", choices=["inspect", "setup", "selftest", "verify", "resume", "full"]
    )
    p.add_argument("bench", nargs="?", choices=["gr1", "twin", "both"])
    p.add_argument("route", nargs="?", choices=list(ROUTES))
    p.add_argument("--gpu", type=int, choices=range(8))
    p.add_argument("--step0-only", action="store_true")
    a = p.parse_args()
    if a.step0_only and a.stage != "selftest":
        p.error("--step0-only requires selftest")
    resuming = a.stage == "resume"
    if resuming:
        if a.bench or a.route or a.gpu is not None:
            p.error("resume accepts no override")
        args = load(AUTH)
        a = argparse.Namespace(**args["args"])
        os.environ["R13_NATIVE_T5"] = args["t5"]
    if a.stage == "full" and (a.bench not in MODEL or not a.route or a.gpu is not None):
        p.error("full {gr1,twin} {C,A,B,S}")
    if a.stage != "full" and a.route:
        p.error("route only for full")
    selected = [a.bench] if a.bench in MODEL else list(MODEL)
    if a.stage == "inspect":
        check_wan()
        subprocess.run([sys.executable, "src/resources.py"], check=True)
        subprocess.run([sys.executable, "src/ledger.py"], check=True)
        for b in selected:
            try:
                print(b, validated(b))
            except Exception as exc:
                print(b, "BLOCKED", repr(exc))
        return

    def on_stop(*_):
        shutdown.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGINT, on_stop)
    runlock = lock("controller")

    def refresh():
        while not shutdown.wait(1100):
            status()

    threading.Thread(target=refresh, daemon=True).start()
    if not resuming and a.stage in ["selftest", "setup", "full"]:
        auth = dict(args=vars(a), t5=os.getenv("R13_NATIVE_T5", "0"))
        if a.stage != "full":
            atomic(AUTH, dict(data=auth, sha256=digest(auth)))
    other = [
        x
        for x in json.loads((OUT / "STATUS.json").read_text()).get("blockers", [])
        if not any(x.startswith(b + " ") for b in selected)
    ]
    errors = []
    check_wan()
    for b in selected:
        try:
            if a.stage == "setup":
                setup(b)
                continue
            sig, device = prepare(b, a.gpu, bind=a.stage == "selftest" and not resuming)
            if a.stage == "full":
                gate(b, sig)
                if resuming:
                    check(args.get("full_signature") == sig, "changed full signature")
                else:
                    auth["full_signature"] = sig
                    atomic(AUTH, dict(data=auth, sha256=digest(auth)))
            print("signature", b, sig, flush=True)
            if a.stage == "selftest":
                selftest(b, sig, device, a.step0_only)
            elif a.stage == "verify":
                print(gate(b, sig))
                if runroot(b, sig, "full").exists():
                    report(b, sig)
            elif a.stage == "full":
                full(b, sig, a.route)
        except Exception as exc:
            traceback.print_exc()
            errors.append(f"{b} {exc}")
            state = "UNSTABLE" if isinstance(exc, Drift) else "BLOCKED"
            status(
                stage=a.stage,
                blockers=other + errors,
                eta=None,
                **{b: state, b + "_gate": state + " " + str(exc)[:400]},
            )
    if errors:
        raise SystemExit(1)
    status(blockers=other)


if __name__ == "__main__":
    entry()
