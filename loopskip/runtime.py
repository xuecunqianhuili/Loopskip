import json
import os
from pathlib import Path

import torch

from .models.elastic_dit import ElasticDiT


def save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    torch.save(payload, temporary)
    temporary.replace(path)


def log(path, **metrics):
    line = json.dumps(metrics, allow_nan=False)
    print(line, flush=True)
    with Path(path).open("a") as output:
        print(line, file=output)


def move(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def autocast(device, bf16):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda")


def restore(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = ElasticDiT(**payload["metadata"]["shape"], **payload["config"]["model"], initialize=False)
    model.load_state_dict(payload.get("ema", payload["model"]))
    model.requires_grad_(False).eval().to(device)
    return model, payload
