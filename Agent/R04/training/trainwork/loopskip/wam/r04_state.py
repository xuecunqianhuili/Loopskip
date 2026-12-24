"""Checkpoint and sampler adapter for the 05 run. No change to forward, loss or optimizer."""
from pathlib import Path
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from loopedwam.data.plans import elastic_batches, elastic_noise
from loopedwam.utils import lr_factor

IDENTITY = "b1e2b44825b941028bacb659a07b904e"
UPDATES = 21700
PER_EPOCH = 2170
WARMUP = math.ceil(.03 * UPDATES)
MODULES = {"student_action", "step_condition", "gear_condition", "coda_gear_condition", "video_mode_condition"}


def check_state(state):
    update = state["update"]
    if (state["identity"], state["action_horizon"], state["end_prefix"]) != (IDENTITY, 32, 10):
        raise ValueError("Wrong source run or horizon")
    if not 4340 <= update <= UPDATES or (state["epoch"], state["next_micro"]) != divmod(update, PER_EPOCH):
        raise ValueError("Wrong training position")
    if not MODULES <= state.keys() or set(state["ema_trainable"]) != MODULES:
        raise ValueError("Incomplete weights or EMA")
    opt = state["optimizer"]
    for group, base in zip(opt["param_groups"], [.001, .00003], strict=True):
        if group["base_lr"] != base or group["lr"] != base * lr_factor(update - 1, UPDATES, WARMUP):
            raise ValueError("Stored LR does not match the original 10-epoch schedule")
        if any(opt["state"][k]["step"].item() != update for k in group["params"]):
            raise ValueError("Optimizer step mismatch")
    if update > 4340:
        if state["lr_schedule"] != [update, UPDATES, WARMUP] or not state["rank_rng"]:
            raise ValueError("Missing R04 random state or scheduler metadata")


def slices(size, world, rank, seed, epoch, start):
    # The original 4 x 32 draw decides the video path once per group of 32.
    # Keep that draw for BOTH ranks even when splitting a group across two GPUs.
    if world not in (4, 8):
        raise ValueError("Only 4x32 and 8x16 are supported")
    parts = world // 4
    group, part = divmod(rank, parts)
    width = 32 // parts
    for ids in elastic_batches(size, 32, 4, group, seed, epoch, start):
        yield ids[part * width:(part + 1) * width], ids[0]


def draws(ids, first, epoch, seed, dim):
    values = elastic_noise(ids, epoch, seed, dim)
    tau = values[2][0] if first == ids[0] else elastic_noise([first], epoch, seed, dim)[2][0]
    return values, bool(int(tau.item() * 1000) % 2)


def rng_by_rank(device, world):
    np_name, keys, i, present, cached = np.random.get_state()
    own = dict(python=random.getstate(), numpy=(np_name, keys.tolist(), i, present, cached),
               cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state(device))
    # Convert torch RNG snapshots to bytes before NCCL object gathering.
    own.update(cpu=bytes(own["cpu"].tolist()), gpu=bytes(own["gpu"].tolist()))
    rng = [None] * world
    dist.all_gather_object(rng, own)
    return rng


def restore_rng(rng, device, rank, world):
    if not rng:
        # Legacy 05 does not serialize global generators. All training draws are
        # reconstructed by update/epoch/window, including the per-32 fast bit.
        return "legacy keyed generators"
    if len(rng) != world:
        rank = rank * len(rng) // world
    state = rng[rank]
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(torch.tensor(list(state["cpu"]), dtype=torch.uint8))
    torch.cuda.set_rng_state(torch.tensor(list(state["gpu"]), dtype=torch.uint8), device)
    return f"restored {len(rng)}-rank snapshots to {world} ranks"


def link_checkpoint(source, target, immutable=False):
    if target.exists() and target.samefile(source):
        return
    if immutable:
        # Refuse to silently replace an existing epoch with a different trajectory.
        os.link(source, target)
    else:
        tmp = target.with_suffix(".pt.linktmp")
        tmp.unlink(missing_ok=True)
        os.link(source, tmp)
        tmp.replace(target)


def event(path, state):
    with (path.parent.parent / "checkpoint_events.jsonl").open("a") as log:
        print(json.dumps(dict(unix_time=time.time(), path=path.name, bytes=path.stat().st_size, **state)), file=log)


def teacher_evidence(out, update):
    """Read operators actually emitted for the sole compiled function on rank 0."""
    import hashlib
    import re
    record = dict(update=update, compiled_function="dense_action_block", modules=[])
    try:
        from torch._inductor.codecache import PyCodeCache
        for m in PyCodeCache.modules:
            path = Path(m.__file__)
            source = path.read_bytes()
            calls = [line.strip()[:380] for line in source.decode().splitlines() if
                     not line.lstrip().startswith('#') and re.search('scaled_dot_product|flash_attention|efficient_attention', line)]
            if calls:
                record["modules"].append(dict(path=str(path), sha256=hashlib.sha256(source).hexdigest(), calls=calls))
    except Exception as exc:
        # Runtime diagnostics may vary by torch build. Never retry training for this.
        record["diagnostic"] = str(exc)
    with (out.parent / "compiled_sdpa.jsonl").open("a") as log:
        print(json.dumps(record), file=log)
    print(json.dumps(dict(compiled_sdpa=record)), flush=True)
