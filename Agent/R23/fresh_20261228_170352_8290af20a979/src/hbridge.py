"""R23 native comparison and vla-evaluation-harness adapters.

One runner turn is a *planning request*. Only the environment side walks
the action chunk. The harness SQLite step_rows each hold one real control.
"""
from __future__ import annotations

import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from uuid import UUID, uuid4

import anyio
import numpy as np
import vla_eval
from vla_eval.benchmarks.base import StepBenchmark, StepResult
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.orchestrator import Orchestrator
from vla_eval.protocol.numpy_codec import set_image_format
from vla_eval.recording import db_path_for_eval

WORK = Path(os.environ["WORK"]).resolve()
RID = os.environ["RUN_ID"]
ROOT = WORK / "records"
if Path(__file__).resolve().parent != WORK / "src" or RID != "R23_" + WORK.name.removeprefix("fresh_"):
    raise RuntimeError("WORK and run_id mismatch")
if Path(vla_eval.__file__).resolve().parent != WORK / "deps/harness/src/vla_eval":
    raise RuntimeError(f"unexpected framework {vla_eval.__file__}")
set_image_format("raw")
BENCH = "RoboTwinR23"
CAMERAS = ("head", "left", "right")
H = 32
E = 24


def _encode(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    raise TypeError(type(obj))


def _json(d):
    return json.dumps(d, ensure_ascii=False, allow_nan=False, sort_keys=True, default=_encode)


def _save(path, d):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4()}.tmp")
    tmp.write_text(_json(d) + "\n")
    os.replace(tmp, path)


def _line(path, d):
    with path.open("a") as fp:
        fp.write(_json(d) + "\n")


def _inside(path):
    path = Path(path).resolve()
    if WORK not in path.parents:
        raise ValueError(f"outside WORK {path}")
    return path


def _eval_dir(eid):
    if not isinstance(eid, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,179}", eid):
        raise ValueError("invalid eval ID")
    return _inside(ROOT / eid)


def _key(row):
    if row.get("run_id", RID) != RID:
        raise ValueError("row belongs to another run")
    if row["setting"] not in ("clean", "randomized"):
        raise ValueError("bad setting")
    return str(row.get("key") or f'{row["task"]}:{row["setting"]}:{int(row["seed"])}')


def _digest(x):
    return hashlib.sha256(x).hexdigest()


def _files():
    return {k: str(Path(v.__file__).resolve()) for k,v in list(sys.modules.items())
            if getattr(v,"__file__",None) and k.split(".")[0] in
            ("vla_eval","hbridge","sim","policy_r23","envs","fastwam","loopedwam","torch","sapien","numpy",
             "websockets","anyio","msgpack","lazyregistry","sqlite3","PIL","transformers")}


def _identity():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not gpu or "," in gpu:
        raise RuntimeError("one CUDA_VISIBLE_DEVICES device is required per process")
    if not gpu.startswith("GPU-"):
        import subprocess
        gpu = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=uuid", "--format=csv,noheader"],
                                      text=True).strip()
    UUID(gpu.removeprefix("GPU-"))
    return {"pid": os.getpid(), "gpu": gpu, "run_id": RID}


def _obs_fields(obs):
    if set(obs) != {*CAMERAS, "state", "instruction"} or not isinstance(obs["instruction"], str) or not obs["instruction"]:
        raise ValueError("unexpected observation")
    out = {"instruction": obs["instruction"]}
    for name in (*CAMERAS, "state"):
        a = np.asarray(obs[name])
        if name in CAMERAS:
            if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
                raise ValueError(f"{name} invalid native RGB")
        elif a.shape != (14,) or not np.isfinite(a).all():
            raise ValueError("invalid joint vector")
        out[name] = {"shape": list(a.shape), "dtype": a.dtype.str, "sha256": _digest(a.tobytes())}
    return out


def _check_packet(a):
    if not isinstance(a, np.ndarray) or a.shape != (H,14) or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError("model did not produce a finite [32,14] packet")


def _infer(predict, obs, folder, identity, seq, t_recv):
    t_start = time.time_ns()
    attrs = _obs_fields(obs)
    plan = folder / "plans" / f"{seq:04d}"
    plan.mkdir(parents=True, exist_ok=False)
    np.savez(plan / "obs.npz", **obs)
    t0 = time.perf_counter_ns()
    packet, metadata = predict(obs, obs["instruction"], record_dir=plan)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    _check_packet(packet)
    if _obs_fields(obs) != attrs:
        raise ValueError("observation modified during inference")
    np.save(plan / "packet.npy", packet, allow_pickle=False)
    _save(plan / "metadata.json", metadata)
    info = {"service_pid": identity["pid"], "gpu": identity["gpu"], "observation": attrs,
            "queue_ms": (t_start - t_recv) / 1e6, "predict_ms": elapsed_ms, "request_ns": t_recv,
            "start_ns": t_start, "finish_ns": time.time_ns(), "plan_idx": seq, "plan_dir": str(plan),
            "packet_dtype": packet.dtype.str, "packet_sha256": _digest(packet.tobytes()), "batch": 1}
    _save(plan / "inference.json", info)
    return {"actions": packet, "trace": info}


class R23Server(PredictModelServer):
    def __init__(self, predict, policy):
        super().__init__(chunk_size=None, max_batch_size=1, continuous_inference=False)
        self.fn, self.policy, self.identity = predict, policy, _identity()

    async def on_episode_start(self, config, ctx):
        await super().on_episode_start(config, ctx)
        row = config["task"]
        if row["run_id"] != RID or row["policy"] != self.policy or ctx.eval_id != row["eval_id"]+"-"+BENCH:
            raise ValueError("wrong run, eval or policy")
        out = _eval_dir(row["eval_id"])
        if str(db_path_for_eval(out, row["eval_id"])) != ctx.recording_db_path:
            raise ValueError("recording path mismatch")
        ctx.folder = out / "episodes" / str(UUID(ctx.episode_id))
        rec = json.loads((ctx.folder/"episode.json").read_text())
        if any(rec[k] != row[k] for k in ("shard_id","key","eval_id","policy","run_id")) or rec["sid"] != ctx.session_id:
            raise ValueError("episode binding mismatch")
        ctx.lineage = rec
        ctx.instruction = row["instruction"]
        _save(ctx.folder/"service_start.json", dict(self.identity, sid=ctx.session_id, eid=ctx.episode_id,
                                                  policy=self.policy, step=ctx.step, batch=1, chunk_size=self.chunk_size))

    async def on_observation(self, obs, ctx):
        if self.max_batch_size != 1 or self.chunk_size is not None or self.continuous_inference:
            raise RuntimeError("unexpected service configuration")
        ctx.arrival = time.time_ns()
        await super().on_observation(obs, ctx)

    def predict(self, obs, ctx):
        if obs["instruction"] != ctx.instruction:
            raise ValueError("instruction changed in transport")
        out = _infer(self.fn, obs, ctx.folder, self.identity, ctx.step, ctx.arrival)
        out["trace"].update(sid=ctx.session_id, eid=ctx.episode_id)
        _line(ctx.folder / "service_requests.jsonl", {**ctx.lineage, **out["trace"]})
        if ctx.step == 0:
            _save(ctx.folder/"service_modules.json", _files())
        return out

    def _normalize_result(self, result, ctx):
        # The default server silently casts to float32. Preserve the author's
        # action dtype and insist that all 32 rows reach the client unchanged.
        _check_packet(result["actions"])
        return result

    async def on_episode_end(self, result, ctx):
        await super().on_episode_end(result, ctx)
        if hasattr(ctx, "folder"):
            _save(ctx.folder / "service_end.json", dict(self.identity, plans=ctx.step, result=result))


def serve(predict, ready_file, policy="F60"):
    """Blocking real vla-eval service. Publish only after binding a loopback ephemeral port."""
    ready = _inside(ready_file)
    ready.parent.mkdir(exist_ok=True, parents=True)
    if ready.exists():
        raise FileExistsError(ready)
    server = R23Server(predict, policy)
    stop = threading.Event()
    def shutdown(signum, frame):
        stop.set()
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    with vla_eval.serve_background(server, host="127.0.0.1", port=0) as handle:
        published = dict(server.identity, policy=policy, url=handle.url, batch=1, argv=sys.argv,
                         ready_ns=time.time_ns(), version=vla_eval.__version__, modules=_files())
        _save(ready, published)
        print("HARNESS_READY", handle.url, os.getpid(), flush=True)
        while not stop.wait(2):
            if handle._server_future.done():
                handle._server_future.result()
                raise RuntimeError("service stopped unexpectedly")
    _save(ready.with_suffix(".closed.json"), {"closed_ns": time.time_ns(), **server.identity})


class _Episode:
    """No actions or environment references are shared by two episodes."""
    def __init__(self, row, folder, lineage, recorder=None):
        self.row, self.folder, self.recorder = row, _inside(folder), recorder
        self.env, self.done, self.nstep, self.nplan = None, False, 0, 0
        self.last_obs = None
        self.service = None
        self.start = time.time_ns()
        self.folder.mkdir(parents=True, exist_ok=True)
        if (self.folder / "episode.json").exists():
            raise FileExistsError(self.folder)
        self.lineage = dict(lineage, run_id=RID, key=_key(row), env_pid=os.getpid(), start_ns=self.start,
                            task=row["task"], setting=row["setting"], seed=row["seed"], record_dir=str(self.folder))
        self.controls = self.folder / "controls.jsonl"
        self.requests = self.folder / "requests.jsonl"
        _save(self.folder / "episode.json", self.lineage)
        _save(self.folder / "input.json", row)

    def reset(self, factory):
        self.env = factory(dict(self.row), self.folder)
        self.ready_ns = time.time_ns()
        if "instruction" in self.row and self.row["instruction"] != self.env.instruction:
            raise ValueError("reset instruction differs from manifest")
        return self.obs()

    def obs(self):
        if self.done or self.last_obs is not None:
            raise RuntimeError("unexpected planning boundary")
        obs = self.env.obs()
        if obs["instruction"] != self.env.instruction:
            raise ValueError("environment instruction mismatch")
        self.last_obs = _obs_fields(obs)
        self.sent_ns = time.time_ns()
        return obs

    def apply(self, response):
        packet, trace = response["actions"], response["trace"]
        _check_packet(packet)
        if self.done or self.last_obs is None or self.nstep != E * self.nplan:
            raise RuntimeError("actions before observation or after termination")
        if self.last_obs != trace["observation"] or trace["plan_idx"] != self.nplan:
            raise RuntimeError("observation or request number changed")
        if _digest(packet.tobytes()) != trace["packet_sha256"] or packet.dtype.str != trace["packet_dtype"]:
            raise RuntimeError("packet changed in transit")
        if trace.get("eid") != self.lineage.get("eid") or trace.get("sid") != self.lineage.get("sid"):
            raise RuntimeError("cross-episode action")
        identity = {k: trace[k] for k in ("service_pid","gpu")}
        if self.service and identity != self.service:
            raise RuntimeError("service changed mid-episode")
        self.service = identity
        self.last_obs = None
        _line(self.requests, {**self.lineage, **trace, "step_before": self.nstep,
                              "sent_ns": self.sent_ns, "received_ns": time.time_ns()})
        for i, cmd in enumerate(packet[:E]):
            t = time.time_ns()
            cmd = cmd.copy()
            payload = cmd.tolist()
            self.done = bool(self.env.step(cmd))
            rec = {"step_id": self.nstep, "plan_idx": self.nplan, "offset": i, "qpos": payload,
                   "start_ns": t, "end_ns": time.time_ns(), "done": self.done}
            if self.recorder:
                self.recorder.record_step(step=self.nstep, **rec)
            _line(self.controls, rec)
            self.nstep += 1
            if self.done:
                break
        self.nplan += 1
        return self.done

    def result(self):
        end = time.time_ns()
        result = self.env.result()
        if not self.done or self.nstep < 1 or self.nplan != (self.nstep + E - 1) // E:
            raise RuntimeError("episode truncated")
        if self.nstep != result["steps"] or self.nplan != result["plans"]:
            raise RuntimeError(f"native counters differ {self.nstep=} {self.nplan=} {result=}")
        if not result["success"] and self.nstep != result["step_limit"]:
            raise RuntimeError("neither success nor native horizon")
        if any(result[k] != self.lineage[k] for k in ("task", "setting", "seed")):
            raise RuntimeError("environment returned a different scenario")
        metrics = {**result, **self.lineage, **self.service, "end_ns": end, "native_wall_s": result.get("wall_s"),
                   "wall_s": (end-self.start)/1e9, "build_s": (self.ready_ns-self.start)/1e9,
                   "steps_file": str(self.controls), "plans_file": str(self.requests)}
        _save(self.folder / "modules.json", _files())
        _save(self.folder / "result.json", metrics)
        print("NATIVE_TERMINAL", _json(metrics), flush=True)
        return metrics

    def close(self):
        env, self.env = self.env, None
        if env is not None:
            env.close()


def native(row, env_factory, predict, record_dir):
    """Pass direct references to the official deque implementation."""
    from hbridge_native import native as direct
    return direct(row, env_factory, getattr(predict, "__self__", predict), record_dir)


class R23Benchmark(StepBenchmark):
    def __init__(self, manifest_path, manifest_sha256, eval_id, policy, shard_id, num_shards):
        super().__init__()
        raw = _inside(manifest_path).read_bytes()
        if _digest(raw) != manifest_sha256:
            raise ValueError("manifest changed")
        self.rows = json.loads(raw)["rows"]
        self.lineage = dict(eval_id=eval_id, policy=policy, shard_id=shard_id, num_shards=num_shards)
        self.out = _eval_dir(eval_id)
        self.ep = None

    def get_metadata(self):
        # SyncEpisodeRunner uses itertools.count() for None. Native step_lim
        # determines termination. Never inherit the framework fallback cap.
        return {"max_steps": None}

    def get_tasks(self):
        return [{"name":_key(r), "key":_key(r), "index":i, "run_id":RID, **self.lineage}
                for i,r in enumerate(self.rows)]

    def reset(self, task):
        self.cleanup()
        if not self._recorder.is_active:
            raise RuntimeError("recording is required")
        row = self.rows[task["index"]]
        self.ep = _Episode(row, self.out / "episodes" / self._recorder.eid,
                           dict(self.lineage, sid=self._recorder.sid, eid=self._recorder.eid,
                                db=self._recorder.db_path), self._recorder)
        obs = self.ep.reset(_ENV_FACTORY)
        task["instruction"] = obs["instruction"]
        return obs

    def step(self, action):
        done = self.ep.apply(action)
        return StepResult(obs=None if done else self.ep.obs(), reward=0., done=done, info={})

    def make_obs(self, raw_obs, task):
        return raw_obs

    def get_step_result(self, step_result):
        return self.ep.result()

    def cleanup(self):
        ep, self.ep = self.ep, None
        if ep is not None:
            ep.close()


_ENV_FACTORY = None


def _manifest(out, eval_id, policy, n, rows, env_factory):
    if not rows or len({_key(row) for row in rows}) != len(rows):
        raise ValueError("manifest empty or duplicate keys")
    if len({(r["task"],r["setting"],int(r["seed"])) for r in rows}) != len(rows):
        raise ValueError("duplicate scene")
    scripts = [Path(__file__), _inside(inspect.getfile(env_factory)), WORK / "plans/harness.json"]
    data = dict(run_id=RID, eval_id=eval_id, policy=policy, num_shards=n, rows=rows,
                sources={str(p): _digest(p.read_bytes()) for p in scripts})
    manifest = out / "manifest.json"
    with (out / "manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not manifest.exists():
            _save(manifest, data)
        raw = manifest.read_bytes()
        if raw != (_json(data) + "\n").encode():
            raise RuntimeError("run, input, policy, shard count or code changed")
    return str(manifest), _digest(raw)


def run(manifest, env_factory, url, eval_id, shard_id, num_shards, policy="F60"):
    """One process per shard. Input order and output root are shared by all shards."""
    global _ENV_FACTORY
    if _ENV_FACTORY is not None or not 0 <= shard_id < num_shards:
        raise ValueError("one valid shard per process at a time")
    if not re.fullmatch(r"ws://127\.0\.0\.1:\d+", url):
        raise ValueError("expected private loopback service URL")
    out = _eval_dir(eval_id)
    out.mkdir(parents=True, exist_ok=True)
    path, sig = _manifest(out, eval_id, policy, num_shards, list(manifest), env_factory)
    params = dict(manifest_path=path, manifest_sha256=sig, eval_id=eval_id,
                  policy=policy, shard_id=shard_id, num_shards=num_shards)
    config = {"output_dir": str(out), "render":"gpu", "server":{"url": url, "timeout":600.},
              "benchmarks":[{"benchmark":"hbridge:R23Benchmark", "name": BENCH, "mode":"sync",
                             "params":params, "episodes_per_task":1, "max_steps":None,
                             "recording":{"record_step":True,"record_video":False}}]}
    with (out/f"shard_{shard_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        _ENV_FACTORY = env_factory
        try:
            runner = Orchestrator(config, eval_id=eval_id, shard_id=shard_id, num_shards=num_shards)
            prefix = out/f"shard_{shard_id}_{runner._sid}"
            _save(prefix.with_suffix(".config.json"), {"config":config, "argv":sys.argv,
                                                       "pid":os.getpid(), "start_ns":time.time_ns()})
            results = anyio.run(runner.run)
            _save(prefix.with_suffix(".output.json"), results)
            if any(r.get("num_errors") or r.get("partial") for r in results):
                raise RuntimeError(f"framework error, inspect {prefix}.output.json")
            return [ep["metrics"] for r in results for task in r["tasks"] for ep in task["episodes"]]
        finally:
            _ENV_FACTORY = None
