import random
import uuid
from pathlib import Path

import hydra
import torch
import torch.nn.functional as functional
from omegaconf import OmegaConf

from .eval.oracle_labeller import choose, extract
from .models.depth_router import DepthRouter
from .models.elastic_dit import DEPTHS
from .runtime import log, restore, save


def calibrate(directory, files, cfg, gears):
    target = cfg["target_depth"]
    depths = torch.tensor(DEPTHS, dtype=torch.float32)[gears]
    if not depths.min() <= target <= depths.max() or min(cfg["epsilon"]) <= 0:
        raise ValueError("Calibration requires a feasible depth and two positive threshold endpoints")
    ratios = []
    for name in files:
        rows = torch.load(directory / name, weights_only=True, mmap=True)
        start, end = cfg["epsilon"]
        threshold = start + rows["time"] * (end - start)
        penalty = 1 + rows["contact"] * cfg["contact_weight"]
        ratios.append(rows["errors"][:, gears] * (penalty / threshold)[:, None])
    values = torch.cat(ratios)
    values[:, -1] = 0
    low, high = 0.0, float(values.max()) + 1e-6
    best = float("inf")
    for _ in range(26):
        scale = (low + high) * 0.5
        mean = float(depths[(values <= scale).long().argmax(1)].mean())
        if abs(mean - target) < best:
            best, chosen = abs(mean - target), scale
        if mean > target:
            low = scale
        else:
            high = scale
    return [value * chosen for value in cfg["epsilon"]]


def epoch(router, directory, files, cfg, optimizer=None):
    training = optimizer is not None
    device = router.gears.device
    router.train(training)
    paths = list(files)
    if training:
        random.shuffle(paths)
    bins = torch.zeros(7, 7, dtype=torch.long, device=device)
    total = torch.zeros((), device=device)
    for name in paths:
        rows = torch.load(directory / name, map_location="cpu", weights_only=True)
        inputs = rows["state" if cfg["mode"] == "state" else "joint"].to(device)
        labels = choose(rows["errors"].to(device), rows["time"].to(device), rows["contact"].to(device),
                        router.gears, cfg["epsilon"], cfg["contact_weight"])
        order = torch.randperm(len(inputs), device=device) if training else torch.arange(len(inputs), device=device)
        for indices in order.split(cfg["router_batch"]):
            targets = labels[indices]
            with torch.set_grad_enabled(training):
                logits = router(inputs[indices])
                loss = functional.cross_entropy(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.detach() * len(indices)
            actual = router.gears[targets]
            predicted = router.gears[logits.detach().argmax(1)]
            bins.view(-1).scatter_add_(0, actual * 7 + predicted, torch.ones_like(actual))
    bins = bins.cpu()
    count = bins.sum().item()
    return dict(loss=total.item() / count, accuracy=bins.trace().item() / count, count=count,
                labels=bins.sum(1).tolist(), predictions=bins.sum(0).tolist(),
                depth=(bins.sum(0) * torch.tensor(DEPTHS)).sum().item() / count)


@hydra.main(version_base="1.3", config_path="../configs", config_name="stage2_router_robomimic")
def main(cfg):
    cfg = OmegaConf.to_container(cfg, resolve=True)
    if cfg["operation"] not in ("extract", "fit", "both"):
        raise ValueError(cfg["operation"])
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    device = torch.device(cfg["device"])
    output = Path(cfg["output"])
    manifest = output / "labels.pt"
    if cfg["operation"] != "fit":
        model, payload = restore(cfg["checkpoint"], device)
        if payload["config"]["data"]["benchmark"] != cfg["benchmark"]:
            raise ValueError("Benchmark mismatch")
        directory = output / f"labels_{uuid.uuid4().hex[:10]}"
        files = {split: extract(model, payload, cfg, device, split, directory) for split in ("train", "valid")}
        save(dict(directory=directory.name, identity=payload["identity"], files=files, config=cfg), manifest)
        del model, payload
        if cfg["operation"] == "extract":
            return
    header = torch.load(manifest, weights_only=True)
    for key in ("steps", "benchmark", "gripper_weight"):
        if header["config"][key] != cfg[key]:
            raise ValueError(f"Labels and router differ in {key}")
    directory = output / header["directory"]
    files = header["files"]
    first = torch.load(directory / files["train"][0], weights_only=True)
    mode = cfg["mode"]
    inputs = first["state" if mode == "state" else "joint"].size(-1)
    spec = dict(inputs=inputs, mode=mode, width=cfg["width"])
    router = DepthRouter(**spec).to(device)
    if cfg["target_depth"] is not None:
        cfg["epsilon"] = calibrate(directory, files["train"], cfg, router.gears.cpu())
    name = mode + str(cfg["tag"])
    optimizer = torch.optim.AdamW(router.parameters(), lr=cfg["lr"])
    best = float("inf")
    for index in range(cfg["epochs"]):
        train = epoch(router, directory, files["train"], cfg, optimizer)
        valid = epoch(router, directory, files["valid"], cfg)
        log(output / f"{name}.jsonl", epoch=index + 1, epsilon=cfg["epsilon"], train=train, valid=valid)
        if valid["loss"] < best:
            best = valid["loss"]
            save(dict(router=router.state_dict(), spec=spec, config=cfg, identity=header["identity"],
                      epoch=index + 1, valid=valid, name=name), output / f"{name}.pt")


if __name__ == "__main__":
    main()
