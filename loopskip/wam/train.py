"""Stage 1 DDP Elastic Distillation of 7-Gear LoopedWAMSkip from a Frozen Pretrained LoopedWAM Teacher.

Usage (4x A800):
    torchrun --standalone --nproc_per_node=4 -m loopskip.wam.train --config configs/wam_libero/stage1_wam_skip.yaml
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import time
import uuid
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from loopskip.upstream import ensure_loopedwam_path

ensure_loopedwam_path()

from loopedwam.data.latents import LatentCache  # noqa: E402
from loopedwam.data.plans import elastic_batches, elastic_noise, updates_per_epoch  # noqa: E402
from loopedwam.data.windows import Windows  # noqa: E402
from loopedwam.models.loopedwam import load_checkpoint  # noqa: E402
from loopedwam.utils import atomic_save, lr_factor  # noqa: E402

from .model import (  # noqa: E402
    WAM_SKIP_SCHEDULES,
    LoopedWAMSkip,
    balanced_gear_step_sequence,
    wam_skip_payload,
)


def make_batch(windows: Windows, cache: LatentCache, indices):
    real = [max(i, 0) for i in indices]
    batch = windows.batch(real)
    batch["proprio"] = batch["proprio"][:, None]
    batch["first_frame_latents"] = cache.read(real, frames=1)
    batch["sample_valid"] = torch.tensor([i >= 0 for i in indices])
    del batch["image_is_pad"]
    return batch


class TrainableEMA:
    """Power-warmed EMA over trainable parameters of LoopedWAMSkip (excludes frozen 470M Video Expert)."""

    def __init__(self, policy: LoopedWAMSkip, decay: float = 0.999):
        self.decay = float(decay)
        self.modules = {
            "student_action": copy.deepcopy(policy.student_action).eval().requires_grad_(False),
            "step_condition": copy.deepcopy(policy.step_condition).eval().requires_grad_(False),
            "gear_condition": copy.deepcopy(policy.gear_condition).eval().requires_grad_(False),
            "coda_gear_condition": copy.deepcopy(policy.coda_gear_condition).eval().requires_grad_(False),
            "video_mode_condition": copy.deepcopy(policy.video_mode_condition).eval().requires_grad_(False),
        }

    @torch.no_grad()
    def update(self, policy: LoopedWAMSkip, step: int) -> None:
        d = min(self.decay, (step - 1) / (step + 9))
        live = {
            "student_action": policy.student_action,
            "step_condition": policy.step_condition,
            "gear_condition": policy.gear_condition,
            "coda_gear_condition": policy.coda_gear_condition,
            "video_mode_condition": policy.video_mode_condition,
        }
        for name, shadow_mod in self.modules.items():
            src_params = [p.detach() for p in live[name].parameters()]
            dst_params = list(shadow_mod.parameters())
            if dst_params:
                torch._foreach_lerp_(dst_params, src_params, 1.0 - d)
            for sb, mb in zip(shadow_mod.buffers(), live[name].buffers()):
                sb.copy_(mb)

    def state_dict(self) -> dict:
        return {
            name: {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            for name, mod in self.modules.items()
        }

    def load_state_dict(self, state: dict) -> None:
        for name, mod in self.modules.items():
            if name in state:
                mod.load_state_dict(state[name], strict=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="YAML configuration file")
    p.add_argument("--resume", action="store_true", help="Resume from <output>/latest.pt")
    p.add_argument("--deterministic", action="store_true", help="Enable strict deterministic CUDA kernels")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
    if args.deterministic or cfg.get("deterministic", False):
        torch.use_deterministic_algorithms(True)
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")

    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    out = Path(cfg["output"])
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if not args.resume and (out / "latest.pt").exists():
            raise SystemExit(f"{out} already contains latest.pt; pass --resume or use a new output path")

    if cfg["global_batch"] % (world * cfg["microbatch"]):
        raise SystemExit("global_batch must be divisible by world_size * microbatch")

    windows = Windows(cfg["data"], cfg.get("text"))
    cache = LatentCache(cfg.get("latents") or Path(cfg["data"]) / "latents", len(windows), windows.latent_shape)
    if not cache.complete():
        raise SystemExit("Incomplete VAE latent cache; run LoopedWAM precompute_latents.py first")

    teacher, teacher_payload = load_checkpoint(cfg["teacher"], cfg["vae"], device=device)
    policy = LoopedWAMSkip(
        teacher,
        end_prefix=cfg.get("end_prefix", 10),
        gripper_loss=cfg.get("gripper_loss", True),
        enable_fast_video=cfg.get("enable_fast_video", True),
        checkpoint_blocks=cfg.get("checkpoint_blocks", False),
        seed=seed,
    ).to(device)

    params = [param for param in policy.parameters() if param.requires_grad]
    opt = torch.optim.AdamW(
        policy.optimizer_groups(
            action_lr=float(cfg.get("action_lr", 3e-5)),
            cond_lr=float(cfg.get("cond_lr", 1e-3)),
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        ),
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=device.type == "cuda",
    )
    ema = TrainableEMA(policy, decay=float(cfg.get("ema_decay", 0.999))) if rank == 0 else None
    identity = uuid.uuid4().hex

    epoch0, micro0, update = 0, 0, 0
    if args.resume:
        state = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
        policy.load_trainable_state_dict(state)
        opt.load_state_dict(state["optimizer"])
        if rank == 0 and "ema_trainable" in state and state["ema_trainable"] is not None:
            ema.load_state_dict(state["ema_trainable"])
        identity = state.get("identity", identity)
        epoch0, micro0, update = state["epoch"], state["next_micro"], state["update"]
        del state

    runner = (
        DDP(policy, device_ids=[local] if device.type == "cuda" else None, broadcast_buffers=False, gradient_as_bucket_view=True)
        if world > 1
        else policy
    )

    size, epochs = len(windows), int(cfg["epochs"])
    total = updates_per_epoch(size, cfg["global_batch"]) * epochs
    warmup = math.ceil(float(cfg.get("warmup_fraction", 0.03)) * total)
    sequence = balanced_gear_step_sequence(seed, total)
    accumulation = cfg["global_batch"] // (world * cfg["microbatch"])
    micros_per_epoch = math.ceil(size / (cfg["microbatch"] * world))
    normalizer = windows.normalizer["action"]
    scale, offset = normalizer.scale.to(device), normalizer.offset.to(device)
    config_meta = dict(cfg, schedules=list(WAM_SKIP_SCHEDULES), identity=identity)

    def save_ckpt(name: str, ep: int, next_micro: int):
        if rank == 0:
            ema_state = ema.state_dict() if ema is not None else None
            if name == "latest.pt":
                atomic_save(
                    dict(
                        **policy.trainable_state_dict(),
                        ema_trainable=ema_state,
                        optimizer=opt.state_dict(),
                        epoch=ep,
                        next_micro=next_micro,
                        update=update,
                        identity=identity,
                    ),
                    out / name,
                )
            else:
                payload = wam_skip_payload(
                    policy,
                    teacher_payload,
                    windows.benchmark,
                    update,
                    config_meta,
                    dict(epoch=ep, update=update, identity=identity),
                    ema_trainable=ema_state,
                )
                payload["identity"] = identity
                atomic_save(payload, out / name)
        if world > 1:
            dist.barrier()

    log_file = (out / "metrics.jsonl").open("a") if rank == 0 else None
    policy.train()
    for epoch in range(epoch0, epochs):
        start = micro0 if epoch == epoch0 else 0
        logs, started = {}, time.time()
        for micro, indices in enumerate(
            elastic_batches(size, cfg["microbatch"], world, rank, seed, epoch, start), start
        ):
            group = micro // accumulation
            count = min(cfg["global_batch"], size - group * cfg["global_batch"])
            boundary = (micro + 1) % accumulation == 0 or micro + 1 == micros_per_epoch
            if micro % accumulation == 0:
                sched_name = sequence[update]
                gear, steps = WAM_SKIP_SCHEDULES[sched_name]
            sample = {k: v.to(device, non_blocking=True) for k, v in make_batch(windows, cache, indices).items()}
            sample.update(action_scale=scale, action_offset=offset)
            noise, anchor_noise, anchor_tau = elastic_noise(indices, epoch, seed, windows.action_dim)
            sync = runner.no_sync() if world > 1 and not boundary else contextlib.nullcontext()
            with sync:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss, components = runner(
                        sample, gear, steps, noise.to(device), anchor_noise.to(device), anchor_tau.to(device)
                    )
                (loss * world / count).backward()
            for key, value in components.items():
                logs[key] = logs.get(key, 0) + value
            if not boundary:
                continue

            grad = torch.nn.utils.clip_grad_norm_(params, float(cfg.get("grad_clip", 1.0)), error_if_nonfinite=True)
            factor = lr_factor(update, total, warmup)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * factor
            opt.step()
            opt.zero_grad(set_to_none=True)
            update += 1
            if rank == 0 and ema is not None:
                ema.update(policy, update)

            reduced = torch.stack(list(logs.values()))
            if world > 1:
                dist.all_reduce(reduced)
            if rank == 0:
                record = dict(
                    update=update,
                    of=total,
                    epoch=epoch + 1,
                    schedule=sched_name,
                    gear=gear,
                    steps=steps,
                    lr_action=opt.param_groups[1]["lr"],
                    grad_norm=float(grad),
                    seconds=round(time.time() - started, 3),
                    **{k: float(v) / count for k, v in zip(logs, reduced)},
                )
                log_file.write(json.dumps(record) + "\n")
                log_file.flush()
                if update <= 10 or update % int(cfg.get("log_every", 50)) == 0:
                    print(json.dumps(record), flush=True)
            logs, started = {}, time.time()
            epoch_done = micro + 1 == micros_per_epoch
            if update % int(cfg.get("checkpoint_every", 1000)) == 0 or epoch_done:
                save_ckpt("latest.pt", epoch + int(epoch_done), 0 if epoch_done else micro + 1)
            if epoch_done and (epoch + 1 in cfg.get("save_epochs", [epochs]) or epoch + 1 == epochs):
                save_ckpt(f"epoch_{epoch + 1:02d}.pt", epoch + 1, 0)
                if epoch + 1 == epochs:
                    save_ckpt("final.pt", epoch + 1, 0)

    if log_file is not None:
        log_file.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
