"""R23 direct reference. Real author RoboTwinPolicy.step and its own deque."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import torch

from hbridge import WORK, CAMERAS, _Episode, _digest, _identity, _infer, _line, _save
from policy_r23 import deploy_policy


class _AuthorCalls:
    """Observe upstream model calls and forward the author's qpos to RoboTwin."""
    def __init__(self, rec, policy):
        self.ep, self.policy = rec, policy
        self.identity = _identity()
        self.obs = self.packet = None
        self.offset = 0

    def next_input(self, obs):
        self.obs = obs
        return {"observation": {k+"_camera": {"rgb": obs[k]} for k in CAMERAS},
                "joint_action": {"vector": obs["state"]}}

    def get_instruction(self):
        return self.ep.env.instruction

    def __call__(self, image, state, instruction):
        e, obs = self.ep, self.obs
        if e.done or obs is None or e.nstep != e.nplan*24 or e.last_obs is None:
            raise RuntimeError("unexpected upstream query")
        if instruction != self.get_instruction() or not np.array_equal(state, obs["state"]):
            raise RuntimeError("author input mismatch")
        packed_sha = _digest(image.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        state_sha = _digest(state.tobytes())
        response = _infer(self.policy.predict, obs, e.folder, self.identity, e.nplan, time.time_ns())
        trace = response["trace"]
        meta = json.loads((Path(trace["plan_dir"]) / "metadata.json").read_text())
        if (meta["sha256"]["image"] != packed_sha or meta["sha256"]["state"] != state_sha
                or meta["instruction"] != instruction or trace["observation"] != e.last_obs):
            raise RuntimeError("official packed input differs from recorded model input")
        e.service = {k:trace[k] for k in ("service_pid","gpu")}
        _line(e.requests, {**e.lineage, **trace, "step_before":e.nstep, "sent_ns":e.sent_ns,
                           "received_ns": time.time_ns(), "author_image_sha256":packed_sha,
                           "author_state_sha256":state_sha})
        e.nplan += 1
        e.last_obs = self.obs = None
        self.packet = response["actions"]
        self.offset = 0
        return self.packet

    def take_action(self, action, action_type):
        e = self.ep
        if (e.done or action_type != "qpos" or self.packet is None or self.offset >= 24
                or not np.array_equal(action, self.packet[self.offset])):
            raise RuntimeError("author deque or qpos control mismatch")
        t = time.time_ns()
        values = action.tolist()
        e.done = bool(e.env.step(action))
        _line(e.controls, dict(step_id=e.nstep, plan_idx=e.nplan-1, offset=self.offset, qpos=values,
                               start_ns=t, end_ns=time.time_ns(), done=e.done,
                               pending_after_pop=len(self.policy.native.pending)))
        self.offset += 1
        e.nstep += 1


def native(row, env_factory, policy, record_dir):
    source = Path(deploy_policy.__file__).resolve()
    if source != WORK / "deps/LoopedWAM/experiments/robotwin/loopedwam_policy/deploy_policy.py":
        raise ImportError(source)
    model = policy.native
    if (not isinstance(model, deploy_policy.RoboTwinPolicy) or not isinstance(model.pending, deque)
            or model.policy is not policy.base or model.replan_steps != 24 or policy.router is not None):
        raise RuntimeError("direct reference requires the official F60 policy")
    ep = _Episode(row, record_dir, dict(policy="F60", eval_id=None, shard_id=None, num_shards=None,
                                        sid=None, eid=None, author_deploy=str(source)))
    proxy = _AuthorCalls(ep, policy)
    original = model.policy
    initial = len(model.pending)
    try:
        first = ep.reset(env_factory)
        deploy_policy.reset_model(model)
        if model.pending:
            raise RuntimeError("author reset left actions")
        model.policy = proxy
        while not ep.done:
            if model.should_request_observation():
                obs = proxy.next_input(first if ep.nplan == 0 else ep.obs())
            else:
                obs = None
            before = ep.nstep
            deploy_policy.eval(proxy, model, obs)
            if ep.nstep != before + 1 or len(model.pending) != 24-proxy.offset:
                raise RuntimeError("author deque did not advance by one")
        return ep.result()
    finally:
        model.policy = original
        remaining = len(model.pending)
        deploy_policy.reset_model(model)
        _save(ep.folder / "author_reset.json", {"source":str(source), "initial_pending":initial,
                                                "remaining":remaining, "after_reset":len(model.pending)})
        ep.close()
