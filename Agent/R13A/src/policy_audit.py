"""One-request diagnostic. Profile read-only Python frames, retaining CPU bytes only until comparison."""
from __future__ import annotations
from collections import deque
import hashlib
import inspect
import json
import sys

import numpy as np
import torch

from policy13 import (StaticRoute, PATHS, CALLS, SPECS, Policy, snapshot, require, elastic,
                      io_summary)
from experiments.robocasa_gr1.policy_server import GR1Policy
from experiments.robotwin.loopedwam_policy.deploy_policy import RoboTwinPolicy
from loopedwam.models.loop_mot import LoopMoT
from loopedwam.data.text import PromptEncoder, DEFAULT_PROMPT

# Literal (visual slot, physical action block) pairs, independent of production slots()/virtual_schedule().
FULL = ((0, 0), (1, 1), (2, 2),
        (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 8),
        (9, 3), (10, 4), (11, 5), (12, 6), (13, 7), (14, 8),
        (15, 3), (16, 4), (17, 5), (18, 6), (19, 7), (20, 8),
        (21, 3), (22, 4), (23, 5), (24, 6), (25, 7), (26, 8),
        (27, 9), (28, 10), (29, 11))
A = FULL[:3] + FULL[15:]
B = ((0, 0), (1, 1), (2, 2),
     (15, 3), (16, 4), (17, 5), (18, 6), (19, 7), (20, 8),
     (22, 4), (24, 6), (26, 8), (27, 9), (28, 10), (29, 11))
EXPECTED = {"A": A, "B": B, "C": FULL, "S": FULL}


class ExplicitOracle:
    """Use the native outer loop with a literal dispatch table, never a filtered production list."""
    infer_action = elastic.LoopedWAME.infer_action
    rollout = elastic.LoopedWAME.rollout

    def __init__(self, net, skip):
        self.net, self.table = net, B if skip else A

    def __getattr__(self, key):
        return getattr(self.net, key)

    def velocity(self, z, tau, conditioning, cache, *, loops, d, native_timestep):
        require(loops == 2 and d == 0.5, "explicit reference is K2/N2 only")
        mot = self.net.student
        expert = mot.mixtures["action"]
        t = expert.time_embedding(elastic.sinusoidal_embedding_1d(expert.freq_dim, native_timestep))
        modulation = expert.time_projection(t).unflatten(1, (6, expert.hidden_dim))
        tmod = modulation + self.net.step_condition(tau.new_full(tau.shape, 0.5))
        x = expert.action_encoder(z)
        freqs = expert.get_freqs(32)
        for slot, physical in self.table:
            x = elastic._block(mot, physical, slot, x, freqs, tmod, conditioning[1],
                               cache[0], cache[1], cache[2], conditioning[2])
        return expert.post(x)


def native_call(bench, policy, obs, text):
    """Unedited GR1Policy.predict_action or RoboTwinPolicy.step; capture exactly the issued prefix."""
    if bench == "gr1":
        return GR1Policy(policy).predict_action(obs, n_action_steps=12)
    commands = []

    class Capture:
        def get_instruction(self):
            return text

        def take_action(self, qpos, action_type):
            require(action_type == "qpos", "native control mode changed")
            commands.append(qpos.copy())

    # Avoid loading a second full checkpoint. The official constructor only initializes these fields.
    adapter = object.__new__(RoboTwinPolicy)
    adapter.policy, adapter.replan_steps, adapter.pending = policy, 24, deque()
    capture = Capture()
    for i in range(24):
        require(adapter.should_request_observation() == (i == 0), "wrong replan boundary")
        adapter.step(capture, obs if i == 0 else None)
    require(adapter.should_request_observation(), "prefix not drained")
    return np.stack(commands)


def code(func):
    return inspect.unwrap(func).__code__


class Trace:
    def __init__(self, net):
        self.net = net
        self.records, self.raw, self.steps, self.reads = {}, {}, [], []
        self.prefills, self.visual = 0, []
        self.events = {
            code(Policy.__call__): self.policy,
            code(PromptEncoder.__call__): self.prompt,
            code(elastic.LoopedWAME.rollout): self.rollout,
            code(elastic.LoopedWAME.velocity): self.velocity,
            code(StaticRoute.velocity): self.velocity,
            code(ExplicitOracle.velocity): self.velocity,
            code(LoopMoT.prefill_video_cache_tensor): self.video,
            code(LoopMoT._build_expert_attention_io): self.attention,
            code(elastic._block): self.block,
            code(elastic.cache_text_kv): self.text_cache,
        }

    def save(self, key, value):
        require(key not in self.records, "duplicate event " + key)
        self.records[key], self.raw[key] = snapshot(value)

    def prompt(self, f, out):
        self.records["prompt"] = f["prompt"]
        self.save("text", out[0])
        self.save("text_mask", out[1])

    def policy(self, f, out):
        self.save("prepared_image", f["image"])
        self.save("state", f["state"])
        self.save("proprio", f["proprio"])
        self.save("normalized", f["action"])
        self.save("physical", out)

    def attention(self, f, out):
        if f["expert"] is self.net.parent.video_expert:
            i = len(self.visual)
            require(f["block"] is f["expert"].blocks[FULL[i][1]], "wrong visual traversal")
            self.visual.append((id(out[1]), id(out[2])))

    def video(self, f, out):
        self.prefills += 1
        require(len(out[0]) == len(out[1]) == len(self.visual) == 30, "visual cache depth mismatch")
        self.cache = (id(out[0]), id(out[1]))
        for i, (k, v) in enumerate(zip(*out)):
            require(self.visual[i] == (id(k), id(v)), "visual K/V slot changed")
            self.save(f"video/{i}/K", k)
            self.save(f"video/{i}/V", v)

    def text_cache(self, f, out):
        self.text_kv = id(out)
        for i, (k, v) in enumerate(out):
            self.save(f"condition/{i}/K", k)
            self.save(f"condition/{i}/V", v)

    def block(self, f, out):
        i, j = f["slot"], f["index"]
        require(self.cache == (id(f["keys"]), id(f["values"])), "cache substituted")
        require((id(f["keys"][i]), id(f["values"][i])) == self.visual[i], "wrong K/V binding")
        k, v = f["text_kv"][j]
        require(f["block"] is self.net.student_action.blocks[j] and k is f["k"] and v is f["v"]
                and self.text_kv == id(f["text_kv"]), "wrong physical block or condition")
        self.reads.append((i, j))
        self.save(f"block/{len(self.reads)-1}", out)

    def velocity(self, f, out):
        i = len(self.steps)
        self.steps.append(dict(loops=f["loops"], d=f["d"], native_timestep=f["native_timestep"].item()))
        self.save("noise" if i == 0 else f"update/{i-1}", f["z"])
        self.save(f"velocity/{i}", out)
        self.save(f"tmod/{i}", f["tmod"])

    def rollout(self, f, out):
        self.save(f"update/{len(self.steps)-1}", out)
        self.save("times", f["times"])
        self.save("deltas", f["deltas"])
        self.save("latents", f["sample"]["first_frame_latents"])
        self.save("context_with_state", f["context"])
        self.save("attention", f["attention"])

    def observe(self, frame, event, value):
        if event == "return" and value is not None:
            receiver = self.events.get(frame.f_code)
            if receiver is not None:
                receiver(frame.f_locals, value)

    def run(self, path, fn):
        previous = sys.getprofile()
        try:
            sys.setprofile(self.observe)
            cmd = fn()
        finally:
            sys.setprofile(previous)
            self.events.clear()
        for name, arr in (cmd.items() if isinstance(cmd, dict) else [("qpos", cmd)]):
            self.save("command/" + name, arr)
        k, n = PATHS[path]
        require(self.prefills == 1 and len(self.steps) == n, "visual or step count")
        require(all(s["loops"] == k and s["d"] == 1/n for s in self.steps), "wrong K/N")
        require(tuple(self.reads) == EXPECTED[path] * n and len(self.reads) == CALLS[path],
                f"unexpected slot trace {self.reads}")
        require("noise" in self.raw and "normalized" in self.raw and "proprio" in self.raw, "incomplete trace")
        self.records.update(prefills=self.prefills, steps=self.steps, action_blocks=len(self.reads),
                            reads=[list(pair) for pair in self.reads])
        return cmd

    def compare(self, other, path):
        require(self.records.keys() == other.records.keys(), f"{path} trace key mismatch")
        for key in self.records:
            if self.records[key] != other.records[key] or self.raw.get(key) != other.raw.get(key):
                raise ValueError(f"{path} first difference at {key}: {self.records[key]} vs {other.records[key]}")
        return hashlib.sha256(json.dumps(self.records, sort_keys=True, allow_nan=False).encode()).hexdigest()


def step0(adapter, obs, text):
    net, bench = adapter.base.model, adapter.bench
    require(adapter.device.type == "cuda", "production Step-0 requires CUDA and native simulation")
    result = dict(bench=bench, t5=adapter.t5, B=1, H=32, E=SPECS[bench][2], seed=42, device=str(adapter.device),
                  checkpoint_sha256=SPECS[bench][3], stats_sha256=SPECS[bench][4], paths={})
    for path in ("C", "A", "S", "B"):
        oracle = ExplicitOracle(net, True) if path == "B" else None
        ref = adapter._configure(path, oracle)
        reference, actual = Trace(net), Trace(net)
        reference.run(path, lambda: native_call(bench, ref, obs, text))
        cmd = actual.run(path, lambda: adapter.predict(path, obs, text)[0])
        trace_sha = reference.compare(actual, path)
        require(actual.records["prompt"] == DEFAULT_PROMPT.format(task=text), "wrong text template")
        if path == "A":
            empty = Trace(net)
            empty.run(path, lambda: native_call(bench, adapter._configure(path, ExplicitOracle(net, False)), obs, text))
            result["empty_deletion_A"] = reference.compare(empty, "empty deletion vs A")
            del empty
        result["paths"][path] = dict(reference="explicit" if oracle else "official", byte_equal=True,
                                     trace_sha256=trace_sha, evidence=actual.records,
                                     io=io_summary(bench, obs, text, cmd))
        del reference, actual
    require(len({r["evidence"]["noise"]["sha256"] for r in result["paths"].values()}) == 1,
            "unequal actual noise across paths")
    result["byte_equal"] = True
    return result
