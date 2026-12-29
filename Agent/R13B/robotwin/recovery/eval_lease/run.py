"""One domain per invocation. 'eval' can only launch terminal F, 'baseline' only E."""

import protocol as deployment
from protocol import *
from metrics import report, verify_card, verified_cards, Drift, timing
import argparse, signal, traceback, math

STOP = False

# Observe both physical GPUs as one lease. For a dual-device service the
# inherited socket transports host arrays, never CUDA tensors or cached KV.
GPU_ROWS={}
_native_query=cuda_query
def cuda_query():
    rows=_native_query()
    GPU_ROWS.update({r['id']:r for r in rows})
    return rows

def budgets(kind):
    # MiB per physical device, including the CUDA context. Policy allocator
    # gets a separate hard ceiling. Calibration keeps just one model alive.
    return (8192,10752,3584,4096,7500) if kind=="full" else (7488,7424,3072,3328,6784)

def pair_ok(job,row,residents):
    dev=job['device']
    rdev=dev["renderer"]
    render=GPU_ROWS.get(rdev["id"])
    if residents or excluded(dev,row,residents) or excluded(rdev,render,residents):return False
    model,sim,ma,sa,cap=budgets(job['kind'])
    job.update(minimum=model+ma-640,required_free_mib=model+ma,
               renderer_minimum=sim+sa,allocator_cap=cap)
    return row["free_mib"]>=model+ma and render["free_mib"]>=sim+sa



def stopped(*a):
    global STOP
    STOP = True


def interrupted():
    return STOP or any((x/q).exists() for x in (R,TRAINING_ROOT/"run") for q in ("stop","stop_eval"))


def training_wait():
    return any((OUT / domain / "run/training_wait").exists() for domain in DOMAINS)


def state(stage, **values):
    record = dict(stage=stage, time=stamp(), pid=os.getpid(), **values)
    write(R / ("baseline.json" if values.get("candidate") == "E" else "eval.json"), record)
    if stage != "RUNNING":
        print(canonical(record), flush=True)


def render_map():
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=str(A / "env/vulkan/usr/lib/x86_64-linux-gnu")
        + ":"
        + os.environ.get("LD_LIBRARY_PATH", ""),
        VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json",
    )
    env.pop("CUDA_VISIBLE_DEVICES", None)
    cmd = [
        sys.executable,
        "-c",
        f"import sys,json;sys.path.insert(0,{str(A / 'src')!r});"
        "from resources import devices;print(json.dumps(devices()))",
    ]
    devices = json.loads(subprocess.check_output(cmd, text=True, env=env).strip().splitlines()[-1])
    issue = A / "review/render_issue.json"
    if not TWIN and issue.exists():
        failed = L.load(issue)
        if failed["runtime"] == sha(A / "checks/gr1_runtime.json"):
            devices = [x for x in devices if x["uuid"] != failed["device"]]
    key = "vk" if TWIN else "egl"
    require(devices and all(d[key] is not None for d in devices), "invalid rendering map")
    return {d["id"]: d for d in devices}


MAX_PER_CARD = 2
GUARD = 4096  # MiB of free memory beyond projected peaks, not per service.
PRESSURE = 3072


def payload(kind, peaks):
    # R13B Twin full 14926, cold 11528, Step-0 on two models 9866 MiB.
    # Include graphics. The multi-episode prefix runs in the cold allocation.
    reserve={"full":18432,"cold":14336,"step0":12288}
    return max(reserve[kind],math.ceil(peaks.get(kind,0)*1.20))


def previous_peaks(sid):
    peaks = {}
    log = LOG / sid / "services.jsonl"
    if log.exists():
        with log.open() as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # A crash can truncate the last append. Logs are only telemetry.
                    continue
                if row.get("sid") == sid:
                    key = row["kind"]
                    peaks[key] = max(peaks.get(key, 0), row.get("peak_mib", 0))
    return peaks


def card_lock(stack, i, peer=None):
    if peer is None:
        f=stack.enter_context((OUT / "shared/run" / f"gpu{i}.lock").open("rb"))
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return f
    require(peer.i == i, "foreign card lock")
    # flock belongs to the open file description. The second parent handle and
    # both children's pass_fds keep it alive regardless of completion order.
    return stack.enter_context(os.fdopen(os.dup(peer.lock.fileno()), "rb"))


def own_mib(dev, pid):
    # Include graphics-only simulator processes absent from --query-compute-apps.
    try:
        from nvjobs import own_usage

        return own_usage(dev["uuid"], pid)
    except (OSError, AssertionError, AttributeError):
        return None


def owned(pid, group):
    if pid == group:
        return True
    try:
        return os.getpgid(pid) == group
    except OSError:
        return False


def excluded(dev, row, residents):
    if not row or row["uuid"] != dev["uuid"] or row["r14c"]:
        return True
    for pid, _, label in row["jobs"]:
        if label == "R14C" or (label == "R13B" and not any(owned(pid, s.proc.pid) for s in residents)):
            return True
    return False


def observe(s, row, peaks):
    usage = own_mib(s.job["device"], s.proc.pid) if row else None
    s.live_mib = sum(usage.values()) if usage is not None else None
    if usage is None and row:
        s.live_mib = (
            sum(int(m) for pid, m, _ in row["jobs"] if str(m).isdigit() and owned(pid, s.proc.pid)) or None
        )
    s.peak_mib = max(s.peak_mib, s.live_mib or 0)
    key = s.job["kind"]
    peaks[key] = max(peaks.get(key, 0), s.peak_mib)
    # Don't stack another service during startup or on incomplete process telemetry.
    s.samples = s.samples + 1 if usage and s.live_mib else 0
    print(
        canonical(
            dict(
                time=stamp(),
                gpu=row,
                pid=s.proc.pid,
                live_mib=s.live_mib,
                peak_mib=s.peak_mib,
                process_mib=usage,
            )
        ),
        file=s.gpu,
        flush=True,
    )


def headroom(residents, peaks):
    # free_mib already accounts for resident processes. Reserve only their growth.
    return sum(max(0, payload(s.job["kind"], peaks) - (s.live_mib or 0)) for s in residents)


def admitted(job, row, residents, peaks):
    if "renderer" in job["device"]:return pair_ok(job,row,residents)
    if excluded(job["device"], row, residents) or len(residents) >= MAX_PER_CARD:
        return False
    if residents and (
        job["kind"] != "full"
        or any(s.job["kind"] != "full" or s.samples < 2 or s.proc.poll() is not None for s in residents)
    ):
        return False
    if residents and (min(s.samples for s in residents)<12 or
                      row["free_mib"]<payload("full",peaks)+GUARD+headroom(residents,peaks)+10240):
        return False
    budget = payload(job["kind"], peaks)
    # service.py checks after creating a CUDA context. The larger entry guard
    # covers startup before that second check.
    job["minimum"] = budget + PRESSURE
    job["required_free_mib"] = budget + GUARD + headroom(residents, peaks)
    return row["free_mib"] >= job["required_free_mib"]


def release_pressure(dev, row, residents, peaks, waiting):
    if "renderer" in dev:
        require(len(residents)==1,"one lane per pair")
        entry=residents[0]
        renderer=dev["renderer"]
        other=GPU_ROWS.get(renderer["id"])
        if waiting or excluded(dev,row,residents) or excluded(renderer,other,residents):
            entry.stop("device unavailable")
            return
        model,sim,ma,sa,cap=budgets(entry.job['kind'])
        graphic=own_mib(renderer,entry.proc.pid)
        graphic_used=sum(graphic.values()) if graphic is not None else 0
        entry.render_peak=max(getattr(entry,"render_peak",0),graphic_used)
        print(canonical(dict(time=stamp(),renderer=other,pid=entry.proc.pid,live_mib=graphic_used,
                             peak_mib=entry.render_peak,process_mib=graphic)),file=entry.gpu,flush=True)
        if (row["free_mib"]<ma-256+max(0,model-(entry.live_mib or 0)) or
            other["free_mib"]<sa-256+max(0,sim-graphic_used)):
            entry.stop("policy or simulator headroom")
        return
    if waiting or excluded(dev, row, residents) or row["free_mib"] < PRESSURE:
        for s in residents:
            s.stop("training priority" if waiting else "GPU pressure or reserved GPU")
    elif all(s.live_mib is not None for s in residents) and (
        row["free_mib"] < PRESSURE + headroom(residents, peaks)
    ):
        # Release the newest lane first and re-sample before shedding its sibling.
        max(residents, key=lambda s: s.started).stop("GPU headroom")


def worklist(cells):
    queues = deployment.shards()
    flat = [cell for queue in queues for cell in queue]
    require(
        len(queues) == NWORKERS and all(type(x) is int for x in flat) and sorted(flat) == sorted(cells),
        "invalid frozen logical workers",
    )
    return queues


def choose_work(queues, done, pending):
    for worker, queue in enumerate(queues):
        if not pending.isdisjoint(queue):
            continue
        for cell in queue:
            if cell not in done:
                return worker, cell
    return None


def next_gate(sid, dev, primary):
    main = dev == primary
    loc = gate(sid, dev)
    for cell in SAMPLES:
        job = dict(sid=sid, device=dev, cell=cell, kind="step0", rep=None, timing=main)
        if not artifact(job).exists():
            return job
        if not main:
            single=dict(job,kind="cold",rep=1,timing=False)
            if not artifact(single).exists(): return single
            continue
        n=probe_size(cell)
        reference=dict(job,kind="cold",rep=1,timing=False,episodes=n)
        if not artifact(reference).exists():return reference
        split=dict(job,kind="cold",rep=2,timing=False,episodes=n-1,interrupt=True)
        if not interrupt_file(loc,cell).exists():return split
        resumed=dict(job,kind="cold",rep=2,timing=False,episodes=n,continuation=True)
        if not interrupt_file(loc,cell,True).exists():return resumed
    return None


class Service:
    def __init__(self, job, peer, peaks):
        self.job = job
        self.i = job["device"]["id"]
        self.proc = None
        self.release = None
        self.cleanup = contextlib.ExitStack()
        self.live_mib = None
        self.peak_mib = self.samples = 0
        self.started = time.monotonic()
        try:
            self.lock = card_lock(self.cleanup, self.i, peer)
            self.fds=[self.lock.fileno()]
            if "renderer" in job["device"]:
                require(peer is None,"one service on a pair")
                self.renderer_lock=card_lock(self.cleanup,job["device"]["renderer"]["id"])
                self.fds.append(self.renderer_lock.fileno())
            tmp = self.cleanup.enter_context(tempfile.TemporaryDirectory(dir=D / "tmp", prefix="eval-"))
            env = simulator_env(tmp, job)
            # Recheck after acquiring the lease and preparing the simulator. The
            # physical card may have changed load since the controller snapshot.
            row = next((g for g in cuda_query() if g["id"] == self.i), None)
            if peer is not None:
                observe(peer, row, peaks)
            if interrupted() or training_wait() or not admitted(job, row, [peer] if peer else [], peaks):
                raise BlockingIOError("GPU no longer eligible")
            job["admission_free_mib"] = row["free_mib"]
            self.folder = LOG / job["sid"]
            self.folder.mkdir(exist_ok=True, parents=True)
            logname = "gpu{}-{}-{}-{}-{}.log".format(
                self.i, job["kind"], job["cell"], job["rep"], time.time_ns()
            )
            self.path = self.folder / logname
            log = self.cleanup.enter_context(self.path.open("x"))
            self.gpu = self.cleanup.enter_context(self.path.with_suffix(".gpu.jsonl").open("x"))
            print(canonical(job), file=log, flush=True)
            self.proc = subprocess.Popen(
                [sys.executable, "-u", str(HERE / "service.py"), canonical(job)],
                cwd=tmp,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=tuple(self.fds),
                start_new_session=True,
            )
            print("started", stamp(), self.proc.pid, self.path, flush=True)
        except BaseException:
            self.cleanup.close()
            raise

    def stop(self, why):
        if self.proc.poll() is not None:
            return
        self.release = why
        print("yielding", self.i, self.proc.pid, why, stamp(), flush=True)
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait()

    def finish(self):
        code = self.proc.wait()
        # The simulator also binds its lifetime to this exact service with PDEATHSIG.
        self.cleanup.close()
        result = dict(
            **self.job,
            log=str(self.path),
            rc=code,
            release=self.release,
            elapsed_s=time.monotonic() - self.started,
            live_mib=self.live_mib,
            peak_mib=self.peak_mib,renderer_peak_mib=getattr(self,"render_peak",None),
            finished=stamp(),
        )
        with (self.folder / "services.jsonl").open("a") as f:
            print(canonical(result), file=f)
        if self.release or code == 75:
            return False
        if code != (86 if self.job.get("interrupt") else 0):
            tail = self.path.read_text(errors="replace")[-1800:]
            cause = f"rc={code}, log={self.path}, {tail}"
            if any(
                s in tail
                for s in (
                    "changed signed input",
                    "first difference",
                    "changed initial",
                    "Step-0 mismatch",
                    "native command mismatch",
                    "render replay mismatch",
                    "drift",
                    "cold first command",
                    "instrumented replay",
                )
            ):
                raise Drift(cause)
            raise RuntimeError(cause)
        L.load(artifact(self.job))
        return True


def progress(sid):
    folder = root("full", sid) / "C"
    present = {p.name for p in folder.glob("*.json")}
    done = set()
    for cell in range(len(L.cells(B))):
        count = 0
        for n in range(L.N[B]):
            name = L.logid(cell, n) + ".json"
            if name in present:
                require(count == n, "gap in signed prefix")
                count += 1
        if count == L.N[B]:
            done.add(cell)
    return done, len(present)


def publish_gate(sid, candidate, cards, primary):
    summary = dict(
        status="PASS",
        sig=sid,
        candidate=candidate,
        primary=primary,
        qualified=sorted(cards),
        acceleration=backend(),
        speed=cards[primary["uuid"]].get("speed"),
        latency=timing(sid),
        scored=False,
        evidence=str(root("cold", sid)),
    )
    write(C / ("eval_gate.json" if candidate == "F" else "baseline_gate.json"), summary)


def supervise(sid, candidate, args):
    devices = render_map()
    if args.gpus:
        selected = set(map(int, args.gpus.split(",")))
        devices = {i: d for i, d in devices.items() if i in selected}
        require(devices, "no supported requested GPU")
    folder = root("cold", sid)
    if (folder / "drift.json").exists():
        raise Drift(str(L.load(folder / "drift.json")))
    primary_file = folder / "primary.json"
    primary = L.load(primary_file) if primary_file.exists() else None
    config=folder/"placement.json"
    if config.exists():
        pair=L.load(config)
        expect=dict(devices[pair["id"]],renderer=devices[pair["renderer"]["id"]])
        require(pair==expect,"pair mapping changed")
        devices[pair["id"]]=pair
        del devices[pair["renderer"]["id"]]
    unpaired=devices.copy()
    cards = {}
    if primary and (gate(sid, primary) / "gate.json").exists():
        cards = verified_cards(sid)
        publish_gate(sid, candidate, cards, primary)
    if primary and not cards:
        require(devices.get(primary["id"]) == primary, "primary GPU needed for incomplete cold pair")
    if list(root("full", sid).glob("differences/*.json")) or list(folder.glob("GPU-*/differences/*.json")):
        raise Drift("unresolved scene drift recorded before interruption")
    # A stop can arrive after the last atomic cold commit but before verification.
    gates_in_progress = {
        i
        for i, d in devices.items()
        if primary and d["uuid"] not in cards and (d == primary or cards) and gate(sid, d).exists()
    }
    active = {}
    cooldown = {}
    cells = set(range(len(L.cells(B))))
    queues = worklist(cells)
    peaks = previous_peaks(sid)
    last_status = 0
    done, count = progress(sid)
    require(not count or cards, "scored data without a gate")
    start_count = count
    start_time = None
    try:
        while True:
            if interrupted():
                return 75
            now = time.monotonic()
            if not active and done == cells:
                break
            raw = cuda_query()
            gpu = {x["id"]: x for x in raw}
            waiting = training_wait()
            if not primary and not config.exists() and not waiting:
                devices=unpaired.copy()
                available=[d for i,d in devices.items() if not excluded(d,gpu.get(i),[])]
                available.sort(key=lambda d:-gpu[d["id"]]["free_mib"])
                if available and gpu[available[0]["id"]]["free_mib"]<payload("cold",peaks)+GUARD:
                    pairs=[(a,b) for a in available for b in available if a!=b and
                        pair_ok(dict(device=dict(b,renderer=a),kind="step0"),gpu[b["id"]],[])]
                    if pairs:
                        a,b=min(pairs,key=lambda x:(x[0]["id"]!=2 and x[1]["id"]!=2,
                            -min(gpu[x[0]["id"]]["free_mib"]-10752,gpu[x[1]["id"]]["free_mib"]-10560)))
                        pair=dict(b,renderer=a)
                        devices[b["id"]]=pair
                        del devices[a["id"]]
                        # The snapshot does not reserve hardware. Bind only after
                        # flock, a second memory check and successful process startup.
            for i in sorted({s.i for s in active.values()}, key=lambda k: gpu.get(k, {}).get("free_mib", 0)):
                row = gpu.get(i)
                residents = [s for s in active.values() if s.i == i]
                for s in residents:
                    observe(s, row, peaks)
                running = [s for s in residents if s.proc.poll() is None]
                if row and len(running) != len(residents):
                    # The nvidia-smi snapshot can still mention a lane that exited
                    # just before poll(). It must not evict a healthy sibling.
                    finished = {s.proc.pid for s in residents if s not in running}
                    gpu[i] = row = dict(row, jobs=[job for job in row["jobs"] if job[0] not in finished])
                if running:
                    release_pressure(devices[i], row, running, peaks, waiting)
                for s in residents:
                    if s.proc.poll() is None:
                        continue
                    del active[i, s.job["lane"]]
                    if not s.finish():
                        cooldown[i] = now + 60
                        continue
                    if s.job["kind"] == "full":
                        done.add(s.job["cell"])
            # Physical availability can change between requests. A new UUID must replay
            # both cold trajectories against the frozen primary before it can take a cell.
            pending = {s.job["cell"] for s in active.values() if s.job["kind"] == "full"}
            occupancy = {i: [s for s in active.values() if s.i == i] for i in devices}
            for i in list(gates_in_progress):
                if occupancy[i]:
                    continue
                d = devices[i]
                if d!=primary and not cards:continue
                if next_gate(sid, d, primary) is not None:
                    continue
                cards[d["uuid"]] = verify_card(sid, d, primary, True)
                gates_in_progress.remove(i)
                publish_gate(sid, candidate, cards, primary)
                print("qualified", stamp(), d, flush=True)
            if not waiting:
                available_ids = sorted(
                    devices,
                    key=lambda i: (
                        len(occupancy[i]),
                        i not in gates_in_progress,
                        devices[i]["uuid"] not in cards,
                        -gpu.get(i, {}).get("free_mib", 0),
                    ),
                )
                for i in available_ids:
                    if interrupted() or training_wait() or len(active) >= args.services:
                        break
                    residents = occupancy[i]
                    if len(residents) >= MAX_PER_CARD or now < cooldown.get(i, 0):
                        continue
                    d = devices[i]
                    if not cards and primary and d != primary:
                        # A secondary cannot score while the primary is pending.
                        if len(active)>=3:continue
                        pending_gate=next_gate(sid,d,primary)
                        if pending_gate is None:
                            gates_in_progress.add(i)
                            continue
                        if not (plan(sid)/"selftest"/(L.logid(pending_gate["cell"],0)+".json")).exists():continue
                    if d["uuid"] not in cards:
                        if residents or not cells - done - pending:
                            continue
                        if (
                            cards
                            and len(cells - done - pending)
                            <= sum(bool(occupancy[k]) for k in gates_in_progress)
                            and i not in gates_in_progress
                        ):
                            continue
                        job = next_gate(sid, d, primary or d)
                        if job is None:
                            gates_in_progress.add(i)
                            continue
                    else:
                        proof = cards[d["uuid"]]
                        require(
                            proof["status"] == "PASS" and proof["device"] == d and proof["sig"] == sid,
                            "host lacks a matching gate",
                        )
                        choice = choose_work(queues, done, pending)
                        if choice is None:
                            continue
                        # A physical lane and a worker's fixed logical B1 slot are
                        # independent. Even a resumed cell occupies its entire worker.
                        worker, cell = choice
                        job = dict(sid=sid, device=d, cell=cell, worker=worker, kind="full", rep=None)
                    if primary is None:
                        if config.exists() and d!=L.load(config):continue
                        if "renderer" not in d and gpu.get(i,{}).get("free_mib",0)<payload("cold",peaks)+GUARD:continue
                    if not admitted(job, gpu.get(i), residents, peaks):
                        continue
                    peer = residents[0] if residents else None
                    lane = 1 - peer.job["lane"] if peer else 0
                    job["lane"] = lane
                    try:
                        service = Service(job, peer, peaks)
                    except BlockingIOError:
                        continue
                    active[i, lane] = service
                    residents.append(service)
                    if primary is None:
                        primary = d
                        if "renderer" in d:L.seal(config,d)
                        L.seal(primary_file,d)
                    if job["kind"] == "full":
                        if start_time is None:
                            start_time = time.monotonic()
                        pending.add(job["cell"])
                    else:
                        gates_in_progress.add(i)
            if time.monotonic() - last_status > 30:
                _, count = progress(sid)
                elapsed = time.monotonic() - start_time if start_time is not None else 0
                rate = (count - start_count) / elapsed if elapsed > 0 else 0
                state(
                    "RUNNING" if active else "WAITING",
                    primary=primary,
                    acceleration=sig(backend()),
                    phase="SCORED" if start_time is not None else "GATES",
                    sig=sid,
                    candidate=candidate,
                    qualified=sorted(cards),
                    waiting_for_training=waiting,
                    committed=count,
                    full_elapsed_s=elapsed,
                    episodes_per_hour=rate * 3600 if rate else None,
                    eta_s=(L.TOTAL[B] - count) / rate if rate else None,
                    expected=L.TOTAL[B],
                    gpu_mib_high_water=peaks,
                    gpu_snapshot=raw,
                    services={
                        f"{i}:{lane}": dict(
                            pid=s.proc.pid,
                            log=str(s.path),
                            kind=s.job["kind"],
                            uuid=s.job["device"]["uuid"],renderer=s.job["device"].get("renderer",s.job["device"]),
                            render_peak=getattr(s,"render_peak",None),
                            cell=s.job["cell"],
                            rep=s.job.get("rep"),episodes=s.job.get("episodes"),
                            continuation=s.job.get("continuation",False),
                            worker=s.job.get("worker"),
                            live_mib=s.live_mib,
                            peak_mib=s.peak_mib,
                            required_free_mib=s.job["required_free_mib"],
                        )
                        for (i, lane), s in active.items()
                    },
                )
                last_status = time.monotonic()
            if not active and done == cells:
                break
            for _ in range(3 if active else 4):
                if interrupted():
                    break
                time.sleep(1)
    finally:
        # A failing child must not prevent release of other service groups and locks.
        for s in active.values():
            try:
                s.stop("controller exit")
            except ProcessLookupError:
                pass
        for s in active.values():
            try:
                s.finish()
            except Exception:
                traceback.print_exc()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["eval", "baseline", "verify"])
    parser.add_argument("--services", type=int, choices=range(1, NWORKERS + 1), default=NWORKERS)
    parser.add_argument("--gpus", help="comma-separated physical ids eligible for execution")
    parser.add_argument("--verify-baseline", action="store_true")
    args = parser.parse_args()
    require(not args.verify_baseline or args.command == "verify", "--verify-baseline needs verify")
    candidate = "E" if args.command == "baseline" or args.verify_baseline else "F"
    require(candidate=="F" and TWIN,"terminal F only")
    if args.command == "verify":
        pointer = R / f"eval_{candidate}.json"
        require(pointer.exists(), f"no signed {candidate} run at {pointer}")
        sid = read(pointer)["sig"]
        require(validate(sid)["model"]["candidate"] == candidate, "wrong checkpoint")
        verified_cards(sid)
        summary = report(sid)
        print("verified", summary["n"], root("full", sid) / "report.json")
        return 0
    signal.signal(signal.SIGINT, stopped)
    signal.signal(signal.SIGTERM, stopped)
    with locked(R / "eval.lock", False):
        sid = None
        try:
            if interrupted():
                return 75
            state("PRECHECK", candidate=candidate)
            sid = create(candidate)
            rc = supervise(sid, candidate, args)
            if rc:
                state("PAUSED", sig=sid, candidate=candidate)
                return rc
            result = report(sid)
            state(
                "COMPLETE",
                sig=sid,
                candidate=candidate,
                episodes=result["n"],
                report=str(root("full", sid) / "report.json"),
            )
            return 0
        except Exception as exc:
            error = dict(
                candidate=candidate, sig=sid, why=str(exc), time=stamp(), traceback=traceback.format_exc()
            )
            drift = isinstance(exc, Drift)
            if drift and sid:
                path = root("cold", sid) / "drift.json"
                if not path.exists():
                    L.seal(path, error)
                write(
                    C / ("eval_gate.json" if candidate == "F" else "baseline_gate.json"),
                    dict(status="UNSTABLE", **error),
                )
            state("UNSTABLE" if drift else "BLOCKED", **{k: v for k, v in error.items() if k != "time"})
            if drift:
                return 65
            raise


if __name__ == "__main__":
    raise SystemExit(main())
