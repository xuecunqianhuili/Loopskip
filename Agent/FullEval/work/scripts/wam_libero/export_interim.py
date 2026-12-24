"""Export a pinned Stage 1 resume checkpoint for independent LIBERO evaluation on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import yaml

from loopskip.wam.model import LoopedWAMSkip, WAM_SKIP_SCHEDULES, load_checkpoint, wam_skip_payload


def check_position(cfg, state, update, source_identity):
    source = state["identity"]
    if not isinstance(source, str) or not re.fullmatch("[a-f0-9]{32}", source):
        raise ValueError("Invalid Stage 1 run identity")
    if source_identity is not None and source != source_identity:
        raise ValueError("Unexpected Stage 1 run identity")
    if (state["action_horizon"], state["end_prefix"]) != (cfg.get("action_horizon", 32), cfg["end_prefix"]):
        raise ValueError("Prediction/execution horizon differs from config")
    info = json.loads((Path(cfg["data"]) / "info.json").read_text())
    if info["benchmark"] != "libero":
        raise ValueError("Expected LIBERO data")
    per_epoch = math.ceil(info["windows"] / cfg["global_batch"])
    if state["update"] != update or not 1 <= update <= per_epoch * cfg["epochs"]:
        raise ValueError(f"Requested update {update}, got {state['update']}")
    epoch, within = divmod(update, per_epoch)
    # next_micro counts microbatches, while update counts optimizer steps.
    micro = state["next_micro"]
    if epoch != state["epoch"] or (not within and micro != 0) or (
        within and (micro < within or micro % within or cfg["global_batch"] % (cfg["microbatch"] * (micro // within)))
    ):
        raise ValueError("Inconsistent epoch or microbatch counter")


def check_tensor(tensor, ref, name):
    if tensor.shape != ref.shape or tensor.dtype != ref.dtype or not torch.isfinite(tensor).all():
        raise ValueError(f"Invalid shape, dtype or finite values in {name}")


def verify_weights(model, state, cfg):
    ema = state["ema_trainable"]
    modules = {"student_action", "step_condition", "gear_condition", "coda_gear_condition", "video_mode_condition"}
    if set(ema) != modules:
        raise ValueError("Expected all five trainable EMA modules")
    # Distinguish updates of one run, including replayed steps with different EMA values.
    digest = hashlib.sha256(json.dumps([state["identity"], state["update"], cfg], sort_keys=True).encode())
    for name in sorted(modules):
        expected = getattr(model, name).state_dict()
        if ema[name].keys() != expected.keys() or state[name].keys() != expected.keys():
            raise ValueError(f"Incomplete weights for {name}")
        for key, ref in expected.items():
            check_tensor(state[name][key], ref, f"{name}.{key}")
            tensor = ema[name][key]
            check_tensor(tensor, ref, f"EMA {name}.{key}")
            digest.update(tensor.contiguous().reshape(-1).view(torch.uint8).numpy())

    optimizer = state["optimizer"]
    params = optimizer["state"]
    seen = set()
    for saved, expected in zip(optimizer["param_groups"], model.optimizer_groups(), strict=True):
        for index, param in zip(saved["params"], expected["params"], strict=True):
            record = params[index]
            if index in seen or record["step"].item() != state["update"]:
                raise ValueError(f"Invalid optimizer state for parameter {index}")
            seen.add(index)
            for key in ("exp_avg", "exp_avg_sq"):
                check_tensor(record[key], param, f"optimizer {index}.{key}")
    if seen != params.keys():
        raise ValueError("Unexpected optimizer state entries")
    return digest.hexdigest()[:32]


def publish(payload, path):
    """Hard-link the finished temporary file to atomically publish without replacing another run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        if not path.exists():
            temp = Path(folder) / "snapshot.pt"
            torch.save(payload, temp)
            try:
                os.link(temp, path)
                return "exported"
            except FileExistsError:
                pass
        existing = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if all(existing.get(k) == payload[k] for k in ("identity", "step", "interim", "source_identity")):
            for key in ("mot", "proprio_encoder", *payload["ema_trainable"]):
                if existing[key].keys() != payload[key].keys() or any(
                    not torch.equal(existing[key][k], v) for k, v in payload[key].items()
                ):
                    raise FileExistsError(f"Conflicting weights at {path}")
            if all(torch.equal(existing["ema_trainable"][m][k], v)
                   for m, module in payload["ema_trainable"].items() for k, v in module.items()):
                return "verified"
        raise FileExistsError(f"Refusing to overwrite {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True, help="Immutable copy or hard link to latest.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--source-identity", help="Require this exact Stage 1 run UUID")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.out.resolve().is_relative_to(Path(cfg["output"]).resolve()):
        parser.error("Use an independent directory outside the live training output")
    state = torch.load(args.resume, map_location="cpu", mmap=True, weights_only=True)
    check_position(cfg, state, args.update, args.source_identity)
    teacher, base = load_checkpoint(cfg["teacher"], cfg["vae"], device="cpu")
    policy = LoopedWAMSkip(teacher, action_horizon=state["action_horizon"], end_prefix=state["end_prefix"],
                           gripper_loss=cfg.get("gripper_loss", True), enable_fast_video=cfg.get("enable_fast_video", True),
                           seed=cfg.get("seed", 42))
    identity = verify_weights(policy, state, cfg)
    policy.load_trainable_state_dict(state)
    progress = dict(identity=identity, source_identity=state["identity"], epoch=state["epoch"],
                    next_micro=state["next_micro"], update=args.update)
    payload = wam_skip_payload(policy, base, "libero", args.update,
                               dict(cfg, schedules=list(WAM_SKIP_SCHEDULES), identity=identity),
                               progress, ema_trainable=state["ema_trainable"])
    payload.update(identity=identity, source_identity=state["identity"], interim=True)
    status = publish(payload, args.out)
    print(json.dumps(dict(status=status, out=str(args.out), **progress)))


if __name__ == "__main__":
    main()
