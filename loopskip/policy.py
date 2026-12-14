from functools import partial

import torch

from .eval.oracle_labeller import choose, errors
from .flow.rectified_flow import euler, start_flow
from .models.depth_router import ALLOWED, DepthRouter, joint_features, state_features
from .runtime import autocast, move, restore


def load_router(path, identity, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["identity"] != identity:
        raise ValueError("Router was fitted to another checkpoint")
    router = DepthRouter(**payload["spec"])
    router.name = payload["name"]
    router.load_state_dict(payload["router"])
    return router.requires_grad_(False).eval().to(device)


class Replay:
    def __init__(self, function, *inputs):
        self.inputs = [value.clone() for value in inputs]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                function(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = function(*self.inputs)

    def __call__(self, *values):
        for dest, value in zip(self.inputs, values, strict=True):
            dest.copy_(value)
        self.graph.replay()
        return self.output.clone()


class Policy:
    def __init__(self, checkpoint, device, router=None, bf16=True):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device)
        self.model, payload = restore(checkpoint, self.device)
        self.metadata = payload["metadata"]
        self.data = payload["config"]["data"]
        self.identity = payload["identity"]
        self.bf16 = bf16
        self.router = load_router(router, self.identity, self.device) if router else None
        self.tails = {gear: partial(self.model.tail, gear=gear) for gear in self.model.gears}
        self.gears = {mode: torch.tensor(gears, device=self.device) for mode, gears in ALLOWED.items()}
        self.begin = self.model.begin

    @torch.inference_mode()
    def accelerate(self, example, backend):
        if backend == "eager":
            return
        if backend == "graph" and self.device.type != "cuda":
            raise ValueError("CUDA Graph requires CUDA")
        batch = move(example, self.device)
        with autocast(self.device, self.bf16):
            noisy, times = start_flow(batch, self.model.horizon, 1)
            observation = self.model.encoder(batch)
            self.begin = torch.compile(self.model.begin, fullgraph=True, dynamic=False)
            hidden, condition = self.begin(observation, noisy, times[0])
            for gear, function in self.tails.items():
                compiled = torch.compile(function, fullgraph=True, dynamic=False)
                expected = function(hidden, condition)
                if backend == "graph":
                    compiled = Replay(compiled, hidden, condition)
                actual = compiled(hidden, condition)
                tol = 0.05 if self.bf16 and self.device.type == "cuda" else 1e-3
                torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)
                self.tails[gear] = compiled

    @torch.inference_mode()
    def sample(self, batch, mode, steps, generator, epsilon=(0.15, 0.30), contact_weight=50.0,
               gripper_weight=5.0, oracle_family="joint"):
        if len(batch["state"]) != 1:
            raise ValueError("Real-time dispatch requires one observation")
        if mode == "router" and self.router is None:
            raise ValueError("Missing router checkpoint")
        batch = move(batch, self.device)
        trace = []
        with autocast(self.device, self.bf16):
            observation = self.model.encoder(batch)
            if mode == "router" and self.router.mode == "state":
                inputs = state_features(observation, batch["state"])
                mode = self.router.gears[self.router(inputs).argmax(1)].item()
            noisy, times = start_flow(batch, self.model.horizon, steps, generator)
            for time in times:
                hidden, condition = self.begin(observation, noisy, time)
                if mode == "oracle":
                    predictions = self.model.all_gears(hidden, condition)
                    deviations = errors(predictions, batch["dims"][:, None, :], gripper_weight)
                    allowed = self.gears[oracle_family]
                    selected = choose(deviations, time, batch["contact"], allowed, epsilon, contact_weight)
                    gear = allowed[selected].item()
                    velocity = predictions[:, gear]
                else:
                    if mode == "router":
                        inputs = joint_features(observation, hidden, batch["state"], time)
                        logits = self.router(inputs)
                        gear = self.router.gears[logits.argmax(1)].item()
                    else:
                        gear = int(mode)
                    velocity = self.tails[gear](hidden, condition)
                noisy = euler(noisy, velocity, steps, batch["dims"])
                trace.append(gear)
        return noisy[0], trace
