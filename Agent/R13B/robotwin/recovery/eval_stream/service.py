"""One fixed B1 policy service, one simulator child, one physical UUID."""

from protocol import *
import ctypes, signal


def ensure_parent():
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() == 1:
        raise SystemExit("missing supervisor")


if __name__ == "__main__":
    ensure_parent()
import numpy as np
import torch
import worker_twin as worker
import policy13 as policy
from policy_audit import Trace, native_call, DEFAULT_PROMPT
from fastpath import Accelerated


class Endpoint(policy.StaticPolicy):
    def __init__(self, model):
        self.model_receipt = model
        original = policy.SPECS[B]
        require(
            model == receipt(model["candidate"], check=False) and original[4] == model["stats_sha256"],
            "invalid supplied model",
        )
        # The native loading contract differs in exactly the SHA of the merged checkpoint.
        # Restore the read-only E description before constructing the timing reference.
        try:
            policy.SPECS[B] = (*original[:3], model["checkpoint_sha256"], original[4])
            source = Path(model["weights"])
            super().__init__(B, source, source.parent / "dataset_stats.json")
        finally:
            policy.SPECS[B] = original

    def predict(self, path, obs, text, *, timed=False):
        require(path == "C", "only C authorized")
        cmd, meta = super().predict(path, obs, text, timed=timed)
        if not timed:
            meta["checkpoint_sha256"] = self.model_receipt["checkpoint_sha256"]
        return cmd, meta

    def step0(self, obs, text):
        net = self.base.model
        reference, actual = Trace(net), Trace(net)
        reference.run("C", lambda: native_call(B, self._configure("C"), obs, text))
        cmd = actual.run("C", lambda: self.predict("C", obs, text)[0])
        digest = reference.compare(actual, "C")
        require(actual.records["prompt"] == DEFAULT_PROMPT.format(task=text), "text template")
        proof = dict(
            reference="official",
            byte_equal=True,
            trace_sha256=digest,
            evidence=actual.records,
            io=policy.io_summary(B, obs, text, cmd),
        )
        return dict(
            bench=B,
            byte_equal=True,
            paths={"C": proof},
            B=1,
            H=32,
            E=E,
            Kv=4,
            Ka=4,
            N=2,
            seed=42,
            t5=self.t5,
            **self.model_receipt,
        )


def replay(p, obs, text, cold=False):
    """Instrument one independent replay. Verify its dispatched bytes against native_call."""
    parts = {}

    @contextlib.contextmanager
    def stage(name):
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        yield
        torch.cuda.synchronize()
        parts[name] = (time.perf_counter_ns() - t) / 1e6

    base = p.base
    net = base.model
    parent = net.parent
    if cold:
        base.text.memo.clear()
    with stage("input"):
        image, state = policy.prepare(B, obs, text, p.device)
    with stage("state_normalize"):
        proprio = base.normalizer["state"].forward(torch.as_tensor(np.asarray(state, dtype=np.float32)))
    with stage("text"):
        context, mask = base.text(DEFAULT_PROMPT.format(task=text))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        with stage("noise"):
            net.eval()
            gen = torch.Generator(device="cpu").manual_seed(42)
            noise = torch.randn((1, 32, DIM), generator=gen, dtype=torch.float32)
        with stage("vae"):
            latents = parent.encode_image(image.unsqueeze(0).to(device=p.device, dtype=torch.float32))
        with stage("state_condition"):
            state = proprio.reshape(1, 1, -1).to(p.device, torch.float32)
            context = context.unsqueeze(0).to(p.device, torch.float32)
            mask = mask.unsqueeze(0).to(p.device, torch.bool)
            context, mask = parent._append_proprio_to_context(context, mask, state[:, 0])
        with stage("visual"):
            video = parent.video_expert.prepare(
                x=latents,
                timestep=latents.new_zeros(len(latents)),
                context=context,
                context_mask=mask,
                action=None,
                fuse_vae_embedding_in_latents=True,
            )
            n = video[0].shape[1]
            attention = parent._build_mot_attention_mask(n, 32, video[9], latents.device)
            keys, values = parent.mot.prefill_video_cache_tensor(
                video[0], video[5], video[2], video[3], video[4], attention[:n, :n]
            )
            cache = (keys, values, attention[n:, :])
        with stage("action_condition"):
            condition = net.conditioning(net.student_action, context, mask)
            z = noise.to(p.device)
            times, deltas = parent.infer_action_scheduler.build_inference_schedule(
                2, z.device, z.dtype, shift_override=1.0
            )
        for j in range(2):
            with stage(f"action_{j}"):
                tau = (times[j] / 1000).expand(len(z))
                v = net.velocity(
                    z, tau, condition, cache, loops=4, d=0.5, native_timestep=times[j].expand(len(z))
                )
            with stage(f"solve_{j}"):
                z = z + v * deltas[j]
        with stage("transfer"):
            action = z[0].float().cpu()
    with stage("postprocess"):
        require(action.shape == (32, DIM) and torch.isfinite(action).all(), "action")
        cmd = policy.package(B, base.normalizer["action"].backward(action[None])[0].numpy())
    return cmd, parts


def native_e_timing(obs,text):
    # Keep one model resident. No CUDA graph, weights or prompts are reused
    # between E and F. Benchmark both with the same physical device and inputs.
    p=Endpoint(receipt("E",check=False))
    def call():return native_call(B,p.base,obs,text)
    def digest(cmd):return policy.io_summary(B,obs,text,cmd)["command"]
    target=digest(call())
    samples=[]
    for j in range(120):
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        command=call()
        torch.cuda.synchronize()
        elapsed=(time.perf_counter_ns()-start)*1e-6
        require(digest(command)==target,"E timing output drift")
        if j>=20:samples.append(elapsed)
    parts={}
    for cold in (False,True):
        cmd,detail=replay(p,obs,text,cold)
        require(digest(cmd)==target,"E instrumented replay changed command")
        parts["uncached_prompt" if cold else "cached_prompt"]=detail
    return dict(**p.model_receipt,command=target,warmup=20,n=len(samples),samples_ms=samples,
                mean_ms=float(np.mean(samples)),p50_ms=float(np.median(samples)),
                p95_ms=float(np.percentile(samples,95)),replay_ms=parts)

class TimedStep:
    def __init__(self,manifest,cell):
        self.manifest=manifest
        self.cell=cell
        self.fast=None
        self.episode=0
    def step0(self,obs,text):
        import gc
        self.baseline=native_e_timing(obs,text)
        gc.collect()
        torch.cuda.empty_cache()
        self.fast=Accelerated(Endpoint(self.manifest["model"]),audit=True,formal=False,cell=self.cell)
        self.fast.episode=self.episode
        return self.fast.step0(obs,text)
    def close(self):
        if self.fast is not None:self.fast.close()

def latency(candidate, path, obs, text):
    require(path=="C","unexpected path")
    baseline=candidate.baseline
    fast=candidate.fast
    candidate=fast.source
    models={"F":candidate}
    def dispatch(p):
        return native_call(B, p.base, obs, text)

    def digest(cmd):
        return policy.io_summary(B, obs, text, cmd)["command"]

    target = {k: digest(dispatch(v)) for k, v in models.items()}
    samples = {k: [] for k in models}
    # Alternate all entries on the same GPU, including the actual deployed B1 service.
    accelerated = []
    key = candidate.model_receipt["candidate"]
    order = sorted(models) + ["accelerated"]
    for j in range(120):
        for k in order if j % 2 == 0 else order[::-1]:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            if k == "accelerated":
                cmd, _ = fast.predict("C", obs, text, timed=True)
            else:
                cmd = dispatch(models[k])
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            require(digest(cmd) == target[key if k == "accelerated" else k],
                    f"{k} timing output drift on repetition {j}")
            if j >= 20:
                (accelerated if k == "accelerated" else samples[k]).append(elapsed)
    result = {"E":baseline}
    for k, p in models.items():
        replays = {}
        for cold in (False, True):
            cmd, parts = replay(p, obs, text, cold)
            require(digest(cmd) == target[k], f"{k} instrumented replay changed command")
            replays["uncached_prompt" if cold else "cached_prompt"] = parts
        x = samples[k]
        result[k] = dict(
            **p.model_receipt,
            command=target[k],
            warmup=20,
            n=100,
            samples_ms=x,
            mean_ms=float(np.mean(x)),
            p50_ms=float(np.percentile(x, 50)),
            p95_ms=float(np.percentile(x, 95)),
            replay_ms=replays,
        )
    return dict(
        models=result,
        accelerated=dict(samples_ms=accelerated, warmup=20, candidate=key,
                         mean_ms=float(np.mean(accelerated)), p50_ms=float(np.median(accelerated)),
                         p95_ms=float(np.percentile(accelerated, 95)),
                         backend=sig(backend()), command=target[key], n=len(accelerated),
                         total_launches=fast.route.count, total_requests=fast.dispatched),
        input_sha256=worker.describe(B, obs),
        text_sha256=sha_text(text),
        uuid=os.environ["CUDA_VISIBLE_DEVICES"],
        entry="official",
        B=1,
    )


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main(job):
    sid, dev, cell, kind, rep = (job[k] for k in ("sid", "device", "cell", "kind", "rep"))
    manifest = validate(sid, check=False)
    loc = gate(sid, dev)
    base = plan(sid)
    hardware = dev
    rec = artifact(job)
    require(
        torch.cuda.device_count() == 1
        and "GPU-" + str(torch.cuda.get_device_properties(0).uuid) == dev["uuid"],
        "wrong visible device",
    )
    free, total = torch.cuda.mem_get_info()
    if free < job["minimum"] * (1 << 20):
        raise SystemExit(75)
    allocator_cap=job.get("allocator_cap",13312 if kind=="step0" else 9216)
    torch.cuda.set_per_process_memory_fraction(min(0.96,allocator_cap*(1<<20)/total))
    worker.runroot = lambda b, s, k: root("full", sid) if k == "full" else loc
    worker.ROUTES = "C"
    worker.latency = latency if job.get("timing") else lambda *args: None

    served = 0
    engine = None
    engine_sig = sig(backend())
    scene_dir=base/("full" if kind=="full" else "selftest")
    if job.get("continuation"):
        interrupted=L.load(interrupt_file(loc,cell))
        require(interrupted["pid"]!=os.getpid() and interrupted["sha"]==[sha(q) for q in prefix_files(loc,cell)],"drift: invalid saved prefix")
    rows={r["trial"]:r for r in L.load(base/"layout.json") if r["cell"]==cell}

    def commit(p, x):
        nonlocal served
        if "kind" not in x:
            i=x["replay"]["trial"]
            prev=L.load(scene_dir/(L.logid(cell,i-1)+".json")) if i else None
            validate_scene(rows[i],x,prev)
            require(p==scene_dir/(L.logid(cell,i)+".json"),"scene path")
        if "kind" not in x and engine is not None:
            # Scene files are bound exactly once immediately before the first plan.
            engine.episode = p.stem
        if "kind" in x and kind in ("cold", "full"):
            calls = engine.route.count - served
            require(engine.dispatched == engine.route.count and x["queries"] == calls, "backend bypass")
            served = engine.route.count
            x = dict(x, acceleration=dict(backend=engine_sig, requests=calls, graph_replays=calls,
                                          lane=job["lane"], batch=1))
        if "kind" in x:
            i=x["trial"]["trial"]
            scene=L.load(scene_dir/(L.logid(cell,i)+".json"))
            x = dict(x, hardware=hardware, producer_pid=os.getpid(),scene_sha256=L.digest(scene))
            if kind=="cold":
                from metrics import compare_cold
                for old in (loc/"incomplete").glob("*/"+p.name):
                    compare_cold(x,L.load(old),"preempted cold prefix")
        elif kind == "full" and cell in SAMPLES and x["replay"]["trial"]<probe_size(cell):
            # These two initial states were already bound by the engineering gate.
            frozen = L.load(base / "selftest" / p.name)
            if not TWIN:
                primary = L.load(root("cold", sid) / "primary.json")
                evidence = L.load(render(sid, primary, cell, 1) / "0000.json")
                frozen["frame_evidence"]["ego_upright"] = evidence["frame"]["ego_upright"]
            require(L.digest(x) == L.digest(frozen), "changed initial scene vs engineering gate")
        require(p.resolve().is_relative_to(D), "external commit")
        L.seal(p, x)

    worker.seal = commit
    owner = next(i for i, cells in enumerate(shards()) if cell in cells)
    logical = dict(worker=owner, slot=0)
    if kind == "full":
        require(job["worker"] == owner, "harness worker mismatch")
        primary = L.load(root("cold", sid) / "primary.json")
        from metrics import authorize
        authorize(sid, dev, primary)
    args = (B, base, cell, "C", rep, logical, kind)
    require(manifest["protocol"]["acceleration"] == backend(), "unsigned acceleration backend")
    engine=(TimedStep(manifest,cell) if job.get("timing") else
            Accelerated(Endpoint(manifest["model"]),audit=kind=="step0",formal=kind=="full",cell=cell))
    try:
        worker.records(*args, policy=engine,episodes=job.get("episodes",1))
    finally:
        engine.close()
    if job.get("interrupt"):
        L.seal(interrupt_file(loc,cell), dict(pid=os.getpid(),sha=[sha(q) for q in prefix_files(loc,cell)]))
        os._exit(86)
    if job.get("continuation"):
        require(interrupted["sha"]==[sha(q) for q in prefix_files(loc,cell)],"drift: prefix modified")
        L.seal(interrupt_file(loc,cell,True),dict(pid=os.getpid(),previous=interrupted["pid"],sha=interrupted["sha"],last=sha(rec)))


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
