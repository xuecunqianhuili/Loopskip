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
from loopedwam.data.plans import updates_per_epoch  # noqa: E402
from loopedwam.data.windows import Windows  # noqa: E402
from loopedwam.models.loopedwam import load_checkpoint  # noqa: E402
from loopedwam.utils import atomic_save, lr_factor  # noqa: E402
from .observations import observation_cache
from .throughput import FrozenTeacherGraph, prefetch_one
from .training_log import align_training_log
from . import r04_state

from .model import (  # noqa: E402
    FAST_COMPATIBLE_GEARS,
    WAM_SKIP_SCHEDULES,
    LoopedWAMSkip,
    balanced_gear_step_sequence,
    dense_action_block,
    wam_skip_payload,
)


def activation_budget(available_gib, horizon, batch):
    """Budget for retained action layers. Reserve headroom for DDP, the anchor and co-tenants."""
    # Probe estimates for 32 windows per rank, rounded up for fragmentation.
    per_layer = 0.15 if horizon == 8 else 0.22
    layers = (available_gib - 20) * 32 / (batch * per_layer)
    return min(300, max(0, int(layers // 10) * 10))


def refresh_budget(policy, cfg, device, rank, world):
    free = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)
    free = min(free, int(torch.cuda.get_device_properties(device).total_memory * .40))
    capacity = torch.tensor(free, dtype=torch.int64, device=device)
    if world > 1:
        dist.all_reduce(capacity, op=dist.ReduceOp.MIN)
    gib = capacity.item() / 2**30
    budget = activation_budget(gib, policy.action_horizon, cfg["microbatch"])
    if budget != policy.activation_budget and rank == 0:
        print(json.dumps(dict(min_available_gib=round(gib, 2), activation_budget=budget)), flush=True)
    policy.activation_budget = budget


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
    p.add_argument("--stop-after-epoch", type=int, help="Stop after saving that epoch, keeping the original LR schedule")
    p.add_argument("--deterministic", action="store_true", help="Enable strict deterministic CUDA kernels")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if not args.resume or args.stop_after_epoch is not None:
        raise SystemExit("R04 only resumes the complete 10-epoch schedule")
    stop_epoch = args.stop_after_epoch if args.stop_after_epoch is not None else int(cfg["epochs"])
    if not 1 <= stop_epoch <= int(cfg["epochs"]):
        p.error("--stop-after-epoch must be within the configured training schedule")
    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
    if world not in (4, 8) or world * cfg["microbatch"] != 128 or torch.cuda.device_count() != world:
        raise SystemExit("Check visible UUIDs and the R04 8x16 / 4x32 launch configuration")
    if not torch.cuda.is_available() or not torch.backends.cuda.is_flash_attention_available():
        raise SystemExit("R04 requires CUDA and a Flash SDPA capable build")
    torch.backends.cuda.enable_flash_sdp(True)
    if args.deterministic or cfg.get("deterministic", False):
        torch.use_deterministic_algorithms(True)
    device = torch.device("cuda", local)
    torch.cuda.set_device(local)
    torch.cuda.set_per_process_memory_fraction(.40, local)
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
    cache = observation_cache(cfg, windows)
    if not cache.complete():
        raise SystemExit("Incomplete VAE latent cache; run LoopedWAM precompute_latents.py first")

    teacher, teacher_payload = load_checkpoint(cfg["teacher"], cfg["vae"], device=device)
    policy = LoopedWAMSkip(
        teacher,
        action_horizon=cfg.get("action_horizon", 32),
        end_prefix=cfg.get("end_prefix", 10),
        gripper_loss=cfg.get("gripper_loss", True),
        enable_fast_video=cfg.get("enable_fast_video", True),
        checkpoint_blocks=cfg.get("checkpoint_blocks", False),
        checkpoint_above=cfg.get("checkpoint_above", 0),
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
        state = torch.load(out / "latest.pt", map_location="cpu", weights_only=True, mmap=True)
        r04_state.check_state(state)
        saved_rng = state.get("rank_rng")
        if (state.get("action_horizon", 32), state.get("end_prefix", 10)) != (policy.action_horizon, policy.end_prefix):
            raise ValueError("Cannot resume a different prediction/execution horizon")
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
    accelerated = device.type == "cuda" and cfg.get("first_frame_only", False) and not (
        args.deterministic or cfg.get("deterministic", False) or os.getenv("WAM_EAGER") == "1"
    )
    policy.dense_first_frame = accelerated and cfg.get("dense_first_frame", False)
    if policy.dense_first_frame and cfg.get("compile_teacher", False) and os.getenv("WAM_NO_COMPILE") != "1":
        # Only the frozen block is compiled. Reuse one graph across physical blocks and timesteps.
        # Keep eager BF16 rounding at fused operator boundaries in the distillation target.
        policy.teacher_block = torch.compile(
            dense_action_block, dynamic=False, fullgraph=True, options={"emulate_precision_casts": True}
        )
    adaptive = accelerated and cfg.get("adaptive_checkpointing", False)
    prefetch = accelerated and os.getenv("WAM_PREFETCH", "1") == "1"
    policy.compact_kv = policy.dense_first_frame and os.getenv("WAM_COMPACT_KV", "1") == "1"
    if policy.compact_kv and os.getenv("WAM_TEACHER_GRAPH", "0") == "1":
        policy.teacher_graph = FrozenTeacherGraph()
    if not all([policy.teacher_graph is not None, policy.teacher_block is not None, prefetch, adaptive]):
        raise RuntimeError("Missing an expected throughput feature")
    restored = r04_state.restore_rng(saved_rng, device, rank, world)
    if rank == 0:
        print(json.dumps(dict(resumed=args.resume, start_update=update, identity=identity,
                              rng=restored, microbatch=cfg["microbatch"], virtual_rank_width=32,
                              memory_fraction=.40, gpu_name=torch.cuda.get_device_name(device),
                              flash_sdp_enabled=torch.backends.cuda.flash_sdp_enabled(),
                              dense_first_frame=policy.dense_first_frame, compile_teacher=policy.teacher_block is not None,
                              emulate_precision_casts=policy.teacher_block is not None,
                              compact_kv=policy.compact_kv, teacher_graph=policy.teacher_graph is not None,
                              prefetch=prefetch, adaptive_checkpointing=adaptive, world_size=world)), flush=True)
    start_update = update

    size, epochs = len(windows), int(cfg["epochs"])
    total = updates_per_epoch(size, cfg["global_batch"]) * epochs
    warmup = math.ceil(float(cfg.get("warmup_fraction", 0.03)) * total)
    sequence = balanced_gear_step_sequence(seed, total)
    accumulation = cfg["global_batch"] // (world * cfg["microbatch"])
    micros_per_epoch = math.ceil(size / (cfg["microbatch"] * world))
    if (size, total, warmup, accumulation, micros_per_epoch) != (277713, 21700, 651, 1, 2170):
        raise RuntimeError("Unexpected dataset, LR schedule or gradient accumulation")
    normalizer = windows.normalizer["action"]
    scale, offset = normalizer.scale.to(device), normalizer.offset.to(device)
    config_meta = dict(cfg, schedules=list(WAM_SKIP_SCHEDULES), identity=identity)

    def save_ckpt(name: str, ep: int, next_micro: int, *, missing_only: bool = False):
        rng = r04_state.rng_by_rank(device, world) if name == "latest.pt" else None
        if rank == 0 and (not missing_only or not (out / name).is_file()):
            ema_state = ema.state_dict() if ema is not None and name != "final.pt" else None
            if name == "latest.pt":
                r04_state.link_checkpoint(out / name, out / "previous.pt")
                atomic_save(
                    dict(
                        **policy.trainable_state_dict(),
                        ema_trainable=ema_state,
                        optimizer=opt.state_dict(),
                        action_horizon=policy.action_horizon,
                        end_prefix=policy.end_prefix,
                        epoch=ep,
                        next_micro=next_micro,
                        update=update,
                        identity=identity,
                        rank_rng=rng,
                        lr_schedule=[update, total, warmup],
                        sampler=dict(seed=seed, epoch=ep, next_micro=next_micro, original_group=32),
                        world_size=world,
                    ),
                    out / name,
                )
                if next_micro == 0:
                    r04_state.link_checkpoint(out / name, out / f"resume_{update}.pt", immutable=True)
            elif name == "final.pt":
                r04_state.link_checkpoint(out / "epoch_10.pt", out / name, immutable=True)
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
            r04_state.event(out / name, dict(epoch=ep, next_micro=next_micro, update=update, world_size=world))
        if world > 1:
            dist.barrier()

    # latest.pt is committed before the epoch export. Recover an interrupted export
    # even when the restored epoch already equals the requested epoch count.
    if args.resume and epoch0 and micro0 == 0:
        if rank == 0:
            r04_state.link_checkpoint(out / "latest.pt", out / f"resume_{update}.pt", immutable=True)
        if epoch0 in cfg.get("save_epochs", [epochs]) or epoch0 == epochs:
            save_ckpt(f"epoch_{epoch0:02d}.pt", epoch0, 0, missing_only=True)
        if epoch0 == epochs:
            save_ckpt("final.pt", epoch0, 0, missing_only=True)
    if rank == 0:
        align_training_log(out / "metrics.jsonl", update)
    log_file = (out / "metrics.jsonl").open("a") if rank == 0 else None
    policy.train()
    for epoch in range(epoch0, stop_epoch):
        start = micro0 if epoch == epoch0 else 0
        logs, started = {}, time.time()
        def prepare(shard):
            indices, first = shard
            batch = make_batch(windows, cache, indices)
            noise, fast = r04_state.draws(indices, first, epoch, seed, windows.action_dim)
            if prefetch:
                batch = {k: v.pin_memory() for k, v in batch.items()}
                noise = tuple(t.pin_memory() for t in noise)
            return batch, noise, fast

        indices = r04_state.slices(size, world, rank, seed, epoch, start)
        batches = prefetch_one(indices, prepare) if prefetch else map(prepare, indices)
        for micro, (batch, noise, fast) in enumerate(batches, start):
            group = micro // accumulation
            count = min(cfg["global_batch"], size - group * cfg["global_batch"])
            boundary = (micro + 1) % accumulation == 0 or micro + 1 == micros_per_epoch
            if micro % accumulation == 0:
                if adaptive and (update == start_update or update % 21 == 0):
                    refresh_budget(policy, cfg, device, rank, world)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                sched_name = sequence[update]
                gear, steps = WAM_SKIP_SCHEDULES[sched_name]
            sample = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            sample.update(action_scale=scale, action_offset=offset)
            video_mode = "fast12" if fast and policy.enable_fast_video and gear in FAST_COMPATIBLE_GEARS else "full30"
            sync = runner.no_sync() if world > 1 and not boundary else contextlib.nullcontext()
            with sync:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss, components = runner(
                        sample, gear, steps, *(t.to(device, non_blocking=True) for t in noise), video_mode=video_mode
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
                if update == start_update + 1:
                    r04_state.teacher_evidence(out, update)
                record = dict(
                    update=update,
                    world_size=world, microbatch=cfg["microbatch"], unix_time=time.time(),
                    of=total,
                    epoch=epoch + 1,
                    schedule=sched_name,
                    gear=gear,
                    steps=steps,
                    lr_action=opt.param_groups[1]["lr"],
                    lr_cond=opt.param_groups[0]["lr"],
                    activation_budget=policy.activation_budget,
                    peak_mib=round(torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None,
                    reserved_mib=round(torch.cuda.memory_reserved(device) / 2**20),
                    dense_first_frame=policy.dense_first_frame,
                    compile_teacher=policy.teacher_block is not None,
                    compact_kv=policy.compact_kv, prefetch=prefetch, video_mode=video_mode,
                    teacher_graph=policy.teacher_graph is not None,
                    teacher_replays=policy.teacher_graph.replays if policy.teacher_graph is not None else 0,
                    emulate_precision_casts=policy.teacher_block is not None,
                    grad_norm=float(grad),
                    seconds=round(time.time() - started, 3),
                    **{k: float(v) / count for k, v in zip(logs, reduced)},
                )
                log_file.write(json.dumps(record, allow_nan=False) + "\n")
                log_file.flush()
                if update <= start_update + 10 or update % int(cfg.get("log_every", 50)) == 0:
                    print(json.dumps(record), flush=True)
            logs, started = {}, time.time()
            epoch_done = micro + 1 == micros_per_epoch
            if update % int(cfg.get("checkpoint_every", 1000)) == 0 or epoch_done or (adaptive and update == start_update + 21):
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
