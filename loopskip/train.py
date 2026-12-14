import math
import os
import random
import uuid
from copy import deepcopy
from pathlib import Path

import hydra
import torch
import torch.distributed as distributed
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data.chunks import Chunks, describe
from .flow.losses import objective
from .flow.rectified_flow import training_pair
from .models.elastic_dit import ElasticDiT
from .runtime import autocast, log, move, save


def batches(dataset, train, rank, seed, start, device):
    batch_size = train["batch_size"]
    count = max(1, len(dataset) // batch_size)
    weights = torch.cat([torch.full((size,), 1 / size if train["balanced"] else 1.0)
                         for size in dataset.task_lengths])
    generator = torch.Generator()
    sampler = WeightedRandomSampler(weights, count * batch_size, generator=generator)
    loader = DataLoader(dataset, sampler=sampler, batch_size=batch_size, num_workers=train["workers"],
                        generator=torch.Generator().manual_seed(seed), pin_memory=device.type == "cuda",
                        persistent_workers=train["workers"] > 0)
    epoch, skip = divmod(start, count)
    while True:
        generator.manual_seed(seed + rank + 10000 * epoch)
        for index, batch in enumerate(loader):
            if index >= skip:
                yield move(batch, device)
        epoch += 1
        skip = 0


@torch.no_grad()
def validate(model, loader, device, bf16):
    model.eval()
    errors = {}
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(123)
        if device.type == "cuda":
            torch.cuda.manual_seed(123)
        for batch in loader:
            batch = move(batch, device)
            noisy, time, target = training_pair(batch)
            with autocast(device, bf16):
                hidden, condition = model.begin(model.encoder(batch), noisy, time)
                if model.regime == "elastic":
                    predictions = model.all_gears(hidden, condition).unbind(1)
                else:
                    predictions = [model.tail(hidden, condition, model.gears[0])]
            for gear, prediction in zip(model.gears, predictions):
                values = ((prediction.float() - target).square() * batch["mask"]).sum((1, 2))
                values = values / batch["mask"].sum((1, 2))
                errors.setdefault(gear, []).append(torch.stack([batch["task"], values], dim=1))
    results = {}
    for gear, rows in errors.items():
        tasks, losses = torch.cat(rows).cpu().unbind(1)
        results[gear] = {transform.task["name"]: losses[tasks == index].mean().item()
                         for index, transform in enumerate(loader.dataset.transforms) if (tasks == index).any()}
    return results


def run(config, rank, world, device):
    train, seed = config["train"], config["seed"]
    output = Path(config["output"])
    output.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    resume = torch.load(config["resume"], map_location="cpu", weights_only=True) if config["resume"] else None
    if resume:
        for key in ("data", "model", "seed"):
            if config[key] != resume["config"][key]:
                raise ValueError(f"Resume changed {key}")
    metadata = resume["metadata"] if resume else describe(config["data"])
    model = ElasticDiT(**metadata["shape"], **config["model"], initialize=resume is None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["lr"], betas=(0.9, 0.95),
                                  weight_decay=train["weight_decay"])
    start = 0
    if resume:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        start = resume["step"]
    if start >= train["steps"]:
        raise ValueError("Set train.steps above the starting step")
    policy = model
    if world > 1:
        policy = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    dataset = Chunks(metadata, config["data"]["root"], model.horizon)
    stream = batches(dataset, train, rank, seed, start, device)
    if rank == 0:
        writer = None
        if train["tensorboard"]:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(output / "events", purge_step=start + 1)
        ema = deepcopy(model).requires_grad_(False).eval()
        if resume:
            ema.load_state_dict(resume["ema"])
        ema_parameters = list(ema.parameters())
        parameters = [param.detach() for param in model.parameters()]
        log(output / "train.jsonl", params=sum(parameter.numel() for parameter in model.parameters()),
            samples=dataset.task_lengths, world=world, start=start, config=config)
        if train["valid_batches"]:
            valid = Chunks(metadata, config["data"]["root"], model.horizon, split="valid")
            indices = torch.randperm(len(valid), generator=torch.Generator().manual_seed(seed))
            loader = DataLoader(valid, batch_size=train["batch_size"],
                                sampler=indices[:train["batch_size"] * train["valid_batches"]].tolist())
    del resume
    for step in range(start + 1, train["steps"] + 1):
        batch = next(stream)
        torch.random.default_generator.manual_seed(seed + rank + 10000 * step)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed + rank + 10000 * step)
        skip = random.Random(seed + step).randrange(3)
        warmup = min(train["warmup"], train["steps"] // 5)
        progress = max(0, step - warmup) / (train["steps"] - warmup)
        factor = step / warmup if step <= warmup else 0.55 + 0.45 * math.cos(math.pi * progress)
        optimizer.param_groups[0]["lr"] = train["lr"] * factor
        optimizer.zero_grad(set_to_none=True)
        noisy, time, target = training_pair(batch)
        with autocast(device, config["bf16"]):
            predictions = policy(batch, noisy, time, skip)
            loss, terms = objective(predictions, target, batch["mask"], skip,
                                    train["weighting"], train["skip_weight"],
                                    train.get("distill_weight", 0.5))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train["clip"], error_if_nonfinite=True)
        optimizer.step()
        if rank == 0:
            decay = min(train["ema_decay"], (step - 1) / (step + 9))
            torch._foreach_lerp_(ema_parameters, parameters, 1 - decay)
        if step % train["log_every"] == 0 or step in (start + 1, train["steps"]):
            metrics = torch.stack([loss.detach(), norm.detach(), *[term.detach() for term in terms.values()]])
            if world > 1:
                distributed.all_reduce(metrics)
                metrics /= world
            if rank == 0:
                values = metrics.tolist()
                log(output / "train.jsonl", step=step, lr=optimizer.param_groups[0]["lr"],
                    loss=values[0], grad_norm=values[1], terms=dict(zip(terms, values[2:])))
                if writer:
                    writer.add_scalar("train/loss", values[0], step)
                    writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
                    for key, value in zip(terms, values[2:]):
                        writer.add_scalar(f"train/{key}", value, step)
        if step % train["save_every"] == 0 or step == train["steps"]:
            if rank == 0:
                if train["valid_batches"]:
                    metrics = validate(ema, loader, device, config["bf16"])
                    log(output / "train.jsonl", step=step, valid=metrics)
                    if writer:
                        for gear, tasks in metrics.items():
                            for name, value in tasks.items():
                                writer.add_scalar(f"valid/{name}/gear_{gear}", value, step)
                path = output / f"step_{step:07d}.pt"
                save(dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(), config=config,
                          metadata=metadata, step=step, identity=uuid.uuid4().hex), path)
                latest = output / ".latest"
                latest.unlink(missing_ok=True)
                latest.symlink_to(path.name)
                latest.replace(output / "latest.pt")
            if world > 1:
                distributed.barrier()
    if rank == 0 and writer:
        writer.close()


@hydra.main(version_base="1.3", config_path="../configs", config_name="stage1_elastic_robomimic")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    device = torch.device(config["device"])
    if device.type == "cuda":
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
    if world > 1:
        distributed.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(config, rank, world, device)
    finally:
        if world > 1:
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()
