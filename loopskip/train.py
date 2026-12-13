"""Stage 1: torchrun-compatible baseline and elastic training."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from loopskip.data import TrajectoryDataset, load_manifest
from loopskip.models import ElasticDiT, ModelConfig
from loopskip.flow.rectified_flow import flow_pair
from loopskip.flow.losses import elastic_loss, masked_mse
from loopskip.utils.runtime import seed_all, to_device, atomic_save, append_json, load_config, runtime_metadata


def train(config, resume=None):
    rank, world, local = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1)), int(os.getenv("LOCAL_RANK", 0))
    device = torch.device(config["train"].get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    torch.set_num_threads(config["train"].get("cpu_threads", 2))
    seed_all(config["seed"])
    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    old = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    if old and (old["config"]["model"] != config["model"] or old["config"]["data"] != config["data"]):
        raise ValueError("Resume requires identical model/data configuration")
    spec = old["data_spec"] if old else load_manifest(config["data"]["manifest"])
    model = ElasticDiT(ModelConfig(**config["model"])).to(device)
    dataset = TrajectoryDataset(spec, model.cfg, stats=old["stats"] if old else None)
    val = TrajectoryDataset(spec, model.cfg, "val", dataset.stats)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=config["seed"])
    tr = config["train"]
    loader_rng = torch.Generator()
    loader = DataLoader(dataset, batch_size=tr["batch_size"], sampler=sampler, num_workers=tr.get("workers", 0), pin_memory=device.type == "cuda", generator=loader_rng)
    val_count = min(len(val), tr.get("val_batches", 10) * tr["batch_size"])
    if val_count < 1:
        raise ValueError("val_batches must be positive")
    val_indices = torch.linspace(0, len(val) - 1, val_count).long().tolist()
    val_loader = DataLoader(Subset(val, val_indices), batch_size=tr["batch_size"], shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr.get("weight_decay", .01))
    step, epoch, offset = 0, 0, 0
    if old:
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        step, epoch, offset = old["step"], old["epoch"], old["batch_offset"]
    # Gear-0 static baselines intentionally leave all core parameters unused.
    unused = tr.get("mode", "elastic") == "static" and tr["gear"] < 6
    wrapped = DDP(model, device_ids=[local] if device.type == "cuda" else None, find_unused_parameters=unused) if world > 1 else model
    seed_all(config["seed"] + rank)
    if old and "rng_states" in old:
        state = old["rng_states"][rank % len(old["rng_states"])]
        torch.set_rng_state(state["cpu"])
        if device.type == "cuda" and state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"], device)
    bf16 = tr.get("bf16", True) and device.type == "cuda"
    amp = lambda: torch.autocast(device.type, dtype=torch.bfloat16) if bf16 else nullcontext()
    if rank == 0:
        (out / "config.json").write_text(json.dumps(config, indent=2))
        (out / "stats.json").write_text(json.dumps(dataset.stats, indent=2))
        (out / "environment.json").write_text(json.dumps(runtime_metadata(), indent=2))
        print(json.dumps({"parameters": sum(p.numel() for p in model.parameters()), "train_frames": len(dataset), "val_frames": len(val), "world_size": world}), flush=True)
    start = time.perf_counter()
    while step < tr["steps"]:
        sampler.set_epoch(epoch)
        loader_rng.manual_seed(config["seed"] + epoch)
        for batch_index, batch in enumerate(loader):
            if batch_index < offset:
                continue
            model.train()
            batch = to_device(batch, device)
            x, target, t = flow_pair(batch["actions"])
            # Counter-based selection is identical on all ranks and on resume.
            skip = int(torch.randint(3, (), generator=torch.Generator().manual_seed(config["seed"] + step)).item())
            optimizer.zero_grad(set_to_none=True)
            with amp():
                if tr.get("mode", "elastic") == "elastic":
                    exits = wrapped(x, t, batch["obs"], deep_supervision=True, skip_gear=skip)
                    loss, metrics = elastic_loss(exits, target, batch["mask"], skip,
                                                tr.get("skip_weight", 1.), tr.get("distill_weight", .5), tr.get("weighting", "final_plus_mean"))
                elif tr["mode"] == "static":
                    if tr["gear"] == 6 and tr.get("static_deep_supervision", True):
                        exits = wrapped(x, t, batch["obs"], deep_supervision=True)
                        loss, metrics = elastic_loss(exits, target, batch["mask"])
                    else:
                        loss = masked_mse(wrapped(x, t, batch["obs"], gear=tr["gear"]), target, batch["mask"])
                        metrics = {"loss": loss.detach()}
                else:
                    raise ValueError("train.mode must be static or elastic")
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr.get("grad_clip", 1.), error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if rank == 0 and (step == 1 or step % tr.get("log_every", 20) == 0):
                row = {"step": step, "seconds": time.perf_counter() - start, "skip_gear": skip, **{k: float(v) for k, v in metrics.items()}}
                append_json(out / "train.jsonl", row)
                print(json.dumps(row), flush=True)
            save = step % tr.get("save_every", 1000) == 0 or step == tr["steps"]
            if save:
                # Validation and logging must not alter training RNG streams.
                rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
                states = [None] * world
                if world > 1:
                    dist.all_gather_object(states, rng)
                else:
                    states[0] = rng
                if rank == 0:
                    model.eval()
                    result = {g: [0., 0.] for g in range(7) if tr.get("mode", "elastic") == "elastic" or g == tr["gear"]}
                    with torch.inference_mode(), torch.random.fork_rng(devices=[local] if device.type == "cuda" else []):
                        torch.manual_seed(config["seed"] + 10000)
                        for vi, vb in enumerate(val_loader):
                            if vi >= tr.get("val_batches", 10):
                                break
                            vb = to_device(vb, device)
                            vx, vy, vt = flow_pair(vb["actions"])
                            for g in result:
                                with amp():
                                    error = masked_mse(model(vx, vt, vb["obs"], gear=g), vy, vb["mask"])
                                count = float(vb["mask"].sum())
                                result[g][0] += float(error) * count
                                result[g][1] += count
                    append_json(out / "validation.jsonl", {"step": step, **{f"flow_mse_g{g}": total / count for g, (total, count) in result.items()}})
                    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config,
                               "stats": dataset.stats, "data_spec": spec, "step": step, "epoch": epoch,
                               "batch_offset": batch_index + 1, "rng_states": states}
                    atomic_save(payload, out / f"step_{step:07d}.pt")
                    atomic_save(payload, out / "latest.pt")
                if world > 1:
                    dist.barrier()
            if step >= tr["steps"]:
                break
        epoch += 1
        offset = 0
    if world > 1:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    args, overrides = parser.parse_known_args()
    train(load_config(args.config, overrides), args.resume)


if __name__ == "__main__":
    main()
