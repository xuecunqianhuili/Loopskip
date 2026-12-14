import torch


def training_pair(batch):
    clean = batch["action"]
    time = torch.rand(len(clean), device=clean.device)
    noise = torch.randn_like(clean) * batch["dims"][:, None, :]
    return torch.lerp(clean, noise, time[:, None, None]), time, noise - clean


def start_flow(batch, horizon, steps, generator=None):
    if steps not in (1, 2, 4):
        raise ValueError("K must be 1, 2 or 4")
    dims = batch["dims"][:, None, :]
    noise = torch.randn(len(dims), horizon, dims.size(-1), device=dims.device, generator=generator)
    times = (1 - torch.arange(steps, device=dims.device) / steps).unsqueeze(1).expand(-1, len(dims))
    return noise * dims, times


def euler(noisy, velocity, steps, dims):
    return (noisy - velocity.float() / steps) * dims[:, None, :]
