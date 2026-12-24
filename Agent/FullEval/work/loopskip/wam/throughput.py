"""Runtime-only optimizations for frozen LoopedWAM computations."""
from concurrent.futures import ThreadPoolExecutor

import torch


def prefetch_one(iterable, fn):
    """Overlap the next CPU batch with the current step, preserving order and exceptions."""
    it = iter(iterable)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="wam-data") as executor:
        pending = None
        for item in it:
            ready = pending.result() if pending is not None else None
            pending = executor.submit(fn, item)
            if ready is not None:
                yield ready
        if pending is not None:
            yield pending.result()


class FrozenTeacherGraph:
    """Per-rank graph for repeated teacher velocity, bound to fresh KV at each forward.

    The teacher never changes. The captured model, inputs and outputs must stay live.
    A new copy of the tiny velocity is returned on every replay since the ten-step
    reference keeps the first velocity for the local target.
    """

    def __init__(self):
        self.graph = None
        self.captures = 0
        self.replays = 0

    @torch.no_grad()
    def bind(self, model, condition, cache, noise):
        _, mask, text = condition
        keys, values, attention = cache
        assert attention is None
        tensors = [mask[:, 0], *keys, *values, *(t for pair in text for t in pair)]
        spec = tuple((t.shape, t.dtype, t.device) for t in [noise, *tensors])
        if self.graph is None:
            self.spec = spec
            self.inputs = [t.contiguous().clone() for t in tensors]
            self.z = torch.empty_like(noise)
            self.tau = noise.new_ones(len(noise))
            self.z.copy_(noise)
            mask, *rest = self.inputs
            count = len(keys)
            kv = (rest[:count], rest[count:2*count], None)
            context = (None, mask[:, None, :].expand(-1, noise.shape[1], -1),
                       list(zip(rest[2*count::2], rest[2*count+1::2])))
            self.model = model
            stream = torch.cuda.Stream(device=noise.device)
            current = torch.cuda.current_stream(noise.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                for _ in range(3):
                    model.velocity(self.z, self.tau, context, kv, teacher=True)
                self.graph = torch.cuda.CUDAGraph()
                self.graph.capture_begin(capture_error_mode="thread_local")
                try:
                    self.output = model.velocity(self.z, self.tau, context, kv, teacher=True)
                finally:
                    self.graph.capture_end()
                self.captures += 1
            current.wait_stream(stream)
        elif self.spec != spec or self.model is not model:
            # Never replay with incompatible inputs. Fixed training batches normally
            # include pad rows, but keep a safe path for variable length datasets.
            return lambda z, t: model.velocity(z, t, condition, cache, teacher=True)
        else:
            for dest, src in zip(self.inputs, tensors):
                dest.copy_(src)
        return self

    @torch.no_grad()
    def __call__(self, z, t):
        self.z.copy_(z)
        self.tau.copy_(t)
        self.graph.replay()
        self.replays += 1
        return self.output.clone()
