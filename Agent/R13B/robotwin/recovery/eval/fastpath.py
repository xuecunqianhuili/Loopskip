"""Single-request LoopedWAM rollout on the UltraFast A800 host-launch graph path.

The graph driver is imported byte-for-byte. Only the TP-specific Rank constructor is
replaced. No decode library, cross-request states, model edits or speculative path.
"""
from backend_lock import driver, harness, backend
from protocol import B, BENCH, E, DIM, require, sig
import sys
import ctypes as C
import numpy as np
import torch
import policy13 as policy
from policy_audit import Trace, FULL
from loopedwam.models.elastic import LoopedWAME


class HostRank(driver.Rank):
    def __init__(self):
        require(torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0, "one GPU per service")
        self.device = 0
        self.rt = C.CDLL("libcudart.so." + torch.version.cuda.split(".")[0])
        self.rt.cudaGetErrorString.restype = C.c_char_p
        self.stream = torch.cuda.Stream(device=0)
        self.handle = driver.Ptr(self.stream.cuda_stream)
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs = {}
        self.capturing = False
        with self.active():
            self.state = torch.zeros(1, dtype=torch.int32, device=0)


class Deferred(Trace):
    """Keep actual tensor references during capture. Read only *after* graph execution."""
    def save(self, key, value):
        require(key not in self.raw, "repeated graph event " + key)
        self.raw[key] = value

    def velocity(self, f, out):
        i = len(self.steps)
        self.steps.append((f["loops"], f["d"], f["native_timestep"]))
        self.save("noise" if i == 0 else f"update/{i-1}", f["z"])
        self.save("velocity/" + str(i), out)
        self.save("tmod/" + str(i), f["tmod"])

    def capture(self, fn):
        previous = sys.getprofile()
        try:
            sys.setprofile(self.observe)
            return fn()
        finally:
            sys.setprofile(previous)
            self.events.clear()

    def verify(self, evidence):
        require(self.prefills == 1 and [list(pair) for pair in self.reads] == evidence["reads"],
                "graph slot drift")
        steps = [dict(loops=k, d=d, native_timestep=t.item()) for k, d, t in self.steps]
        require(steps == evidence["steps"], "graph schedule drift")
        keys = {k for k in evidence if k.startswith(("video/", "block/", "condition/", "velocity/",
                                                    "update/", "tmod/"))}
        keys.update(("noise", "times", "deltas", "latents", "attention", "context_with_state"))
        require(set(self.raw) == keys, "graph audit coverage drift")
        for key, value in self.raw.items():
            require(policy.info(value) == evidence[key], "graph drift at " + key)
        return len(keys)


class GraphRoute:
    # Unedited outer policy retains T5, VAE, FP32 CPU noise reset, state and postprocessing.
    infer_action = LoopedWAME.infer_action

    def __init__(self, model, audit):
        self.model, self.audit = model, audit
        self.rank = HostRank()
        self.count = 0
        self.trace = None
        self.inputs = None

    @property
    def parent(self):
        return self.model.parent

    def eval(self):
        return self.model.eval()

    def build(self, values):
        r = self.rank
        # Compile with placeholders, never send a request twice. No policy output from warmup is used.
        self.inputs = {key: torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)
                       for key, x in values.items()}
        for key, x in self.inputs.items():
            x.fill_(1 if key == "context_mask" else 0)
        sample = {k: v for k, v in self.inputs.items() if k != "noise"}

        def body():
            route = policy.StaticRoute(self.model, "C", False)
            def rollout():
                return route.rollout(sample, (4, 4), self.inputs["noise"])
            if r.capturing and self.audit:
                self.trace = Deferred(self.model)
                result = self.trace.capture(rollout)
            else:
                result = rollout()
            require(route.prefills == 1 and tuple(route.reads) == FULL * 2, "capture traversal drift")
            self.reads = [list(pair) for pair in route.reads]
            self.output = result
            return result

        # Explicit stream + width=None selects UltraFast's non-TP host graph. No native TP kernels.
        r.capture("C", body, width=None, stream=r.stream)
        require("C" in r.graphs, "UltraFast graph missing")

    def rollout(self, sample, schedule, noise):
        require(tuple(schedule) == (4, 4) and tuple(noise.shape) == (1, 32, DIM), "wrong graph schedule")
        values = dict(sample, noise=noise)
        r = self.rank
        original = torch.cuda.current_stream()
        r.stream.wait_stream(original)
        with r.active():
            if self.inputs is None:
                self.build(values)
            require(self.inputs.keys() == values.keys(), "graph input keys changed")
            for key, src in values.items():
                dst = self.inputs[key]
                require((dst.shape, dst.stride(), dst.dtype, dst.device) ==
                        (src.shape, src.stride(), src.dtype, src.device), "graph input drift " + key)
                dst.copy_(src)
            r.launch("C")
            self.count += 1
        original.wait_stream(r.stream)
        return self.output

    def close(self):
        if "C" in self.rank.graphs:
            self.rank.release("C")


class Accelerated:
    def __init__(self, endpoint, *, audit=False, formal=False, cell=0):
        self.source, self.formal = endpoint, formal
        self.route = GraphRoute(endpoint.base.model, audit)
        self.policy = endpoint._configure("C", self.route)
        self.server = harness.NativeB1(self._dispatch)
        self.cell = str(cell)
        self.episode = 0
        self.dispatched = 0

    def _dispatch(self, path, obs, text, *, timed=False):
        require(path == "C", "unapproved route")
        p, g = self.source, self.route
        image, state = policy.prepare(B, obs, text, p.device)
        before = g.count
        chunk = self.policy(image, state, text)
        require(g.count == before + 1, "ultrafast launch count")
        self.dispatched += 1
        cmd = policy.package(B, chunk)
        if timed:
            return cmd, {}
        meta = policy.io_summary(B, obs, text, cmd)
        meta.update(noise=policy.info(g.inputs["noise"]))
        if not self.formal:
            meta.update(path="C", K=4, N=2, d=0.5, Kv=4, H=32, E=E, slot=0, B=1, t5=p.t5,
                        prefills=1, action_blocks=len(g.reads), reads=g.reads, seed=42,
                        image=policy.info(image), state=policy.info(state), chunk=policy.info(chunk),
                        checkpoint_sha256=p.model_receipt["checkpoint_sha256"],
                        stats_sha256=p.model_receipt["stats_sha256"])
        return cmd, meta

    def predict(self, path, obs, text, *, timed=False):
        return self.server.predict(path, obs, text, timed=timed, session_id=self.cell,
                                   episode_id=str(self.episode))

    def step0(self, obs, text):
        proof = self.source.step0(obs, text)
        reference = proof["paths"]["C"]
        ev = reference["evidence"]
        cmd, io = self.predict("C", obs, text)
        require(self.route.trace is not None, "missing graph audit")
        tensors = self.route.trace.verify(ev)
        require(io["image"] == ev["prepared_image"] and io["state"] == ev["state"]
                and io["chunk"] == ev["physical"] and io["command"] == reference["io"]["command"]
                and io["noise"] == ev["noise"] and io["reads"] == ev["reads"], "fast Step-0 mismatch")
        proof["acceleration"] = dict(backend=sig(backend()), equal_tensors=tensors, byte_equal=True,
                                     launches=self.route.count, requests=self.dispatched)
        return proof

    def close(self):
        self.route.close()


def probe(endpoint, obs, text):
    fast = Accelerated(endpoint, audit=True)
    try:
        proof = fast.step0(obs, text)
        # Same execution with a second input, then back to the original. No simulator action from this probe.
        from copy import deepcopy
        alt = deepcopy(obs)
        if B == "twin":
            img = alt["observation"]["head_camera"]["rgb"]
            vec = alt["joint_action"]["vector"]
        else:
            img = alt["video.ego_view"]
            vec = alt["state." + policy.GR1_GROUPS[0][0]]
        img[...] = 255 - img
        vec[...] = np.asarray(vec) + 0.01
        _, other = endpoint.predict("C", alt, text)
        _, reverted = fast.predict("C", alt, text)
        require(other == reverted and other["image"] != proof["paths"]["C"]["evidence"]["prepared_image"],
                "changed observation drift")
        cmd, restored = fast.predict("C", obs, text)
        require(restored["command"] == proof["paths"]["C"]["io"]["command"]
                and restored["chunk"] == proof["paths"]["C"]["evidence"]["physical"],
                "A-B-A graph drift")
        require(fast.route.count == fast.dispatched == 3, "wrong number of graph replays")
        return cmd, dict(domain=BENCH, backend=backend(), slot=0, B=1, E=E, H=32, scored=False,
                         step0=proof["acceleration"], trace=proof["paths"]["C"]["trace_sha256"],
                         calls=fast.dispatched, graph_replays=fast.route.count, a_b_a=True,
                         command=restored["command"], noise=restored["noise"])
    finally:
        fast.close()
