from pathlib import Path

import torch
from torch.utils.data import DataLoader

from loopskip.data.chunks import Chunks
from loopskip.flow.rectified_flow import euler, start_flow
from loopskip.models.depth_router import joint_features, state_features
from loopskip.runtime import autocast, move, save


def errors(predictions, mask, gripper_weight=5.0):
    if gripper_weight < 0:
        raise ValueError("Negative gripper weight")
    difference = predictions.float() - predictions[:, 6:7].float()
    last = mask[:, 0].sum(-1).long() - 1
    gripper = torch.arange(mask.size(-1), device=mask.device) == last[:, None]
    scale = 1 + (gripper_weight ** 0.5 - 1) * gripper
    raw = torch.linalg.vector_norm(difference * (mask * scale[:, None])[:, None], dim=(-2, -1))
    if mask.size(1) > 1:
        valid_steps = (mask.sum(-1) > 0).float().sum(-1).clamp_min(1.0)
        raw = raw * (predictions.size(2) / valid_steps).sqrt()[:, None]
    return raw


def choose(deviations, time, contact, gears, epsilon, contact_weight):
    if min(epsilon) < 0 or contact_weight < 0:
        raise ValueError("Negative Oracle threshold or contact weight")
    threshold = epsilon[0] + time * (epsilon[1] - epsilon[0])
    penalty = 1 + contact_weight * contact
    matches = deviations.index_select(1, gears) * penalty[:, None] <= threshold[:, None]
    matches[:, -1] = True
    return matches.long().argmax(dim=1)


@torch.inference_mode()
def extract(model, payload, cfg, device, split, directory):
    root = cfg["root"] or payload["config"]["data"]["root"]
    data = Chunks(payload["metadata"], root, model.horizon, split)
    generator = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(data, batch_size=cfg["batch_size"], num_workers=cfg["workers"], shuffle=True,
                        generator=generator, pin_memory=device.type == "cuda")
    files, buffer = [], []

    def flush():
        name = f"{split}_{len(files):05d}.pt"
        save({key: torch.cat([row[key] for row in buffer]).cpu() for key in buffer[0]}, Path(directory) / name)
        files.append(name)
        buffer.clear()

    for index, cpu in enumerate(loader):
        if cfg["max_batches"] and index >= cfg["max_batches"]:
            break
        batch = move(cpu, device)
        with autocast(device, cfg["bf16"]):
            observation = model.encoder(batch)
            noisy, times = start_flow(batch, model.horizon, cfg["steps"])
            for time in times:
                hidden, condition = model.begin(observation, noisy, time)
                predictions = model.all_gears(hidden, condition)
                deviations = errors(predictions, batch["mask"], cfg["gripper_weight"])
                labels = choose(deviations, time, batch["contact"], torch.arange(7, device=device),
                                cfg["epsilon"], cfg["contact_weight"])
                row = {key: batch[key] for key in ("task", "episode", "offset", "contact")}
                row["state"] = state_features(observation, batch["state"])
                row["joint"] = joint_features(observation, hidden, batch["state"], time)
                buffer.append(dict(**row, time=time, errors=deviations, label=labels))
                noisy = euler(noisy, predictions[:, 6], len(times), batch["dims"])
        if (index + 1) % cfg["shard_batches"] == 0:
            flush()
    if buffer:
        flush()
    if not files:
        raise ValueError("Empty label set")
    return files
