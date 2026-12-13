import torch
from torch import nn


class DepthRouter(nn.Module):
    def __init__(self, hidden_dim, proprio_dim, width=256, mode="2d", allowed_gears=None):
        super().__init__()
        if mode not in ("1d", "2d"):
            raise ValueError("router mode must be 1d or 2d")
        self.mode = mode
        self.allowed_gears = tuple(range(7) if allowed_gears is None else allowed_gears)
        if not self.allowed_gears or tuple(sorted(set(self.allowed_gears))) != self.allowed_gears or any(g not in range(7) for g in self.allowed_gears):
            raise ValueError("allowed_gears must be a sorted unique subset of 0..6")
        self.net = nn.Sequential(nn.Linear(hidden_dim + proprio_dim + (mode == "2d"), width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 7))
        mask = torch.full((7,), float("-inf"))
        mask[list(self.allowed_gears)] = 0
        self.register_buffer("mask", mask)

    def forward(self, pooled, proprio, t):
        parts = [pooled, proprio]
        if self.mode == "2d":
            parts.append(t[:, None])
        return self.net(torch.cat(parts, -1)) + self.mask


def router_features(model, obs, x, t, mode="2d", prepared=None, encoded=None):
    if mode == "1d":
        # Removing explicit t alone would leak time/noise via the joint Prelude.
        # Canonical zero action/t produces a strictly observation-only feature.
        h, _ = model.prepare(torch.zeros_like(x), torch.zeros_like(t), obs, encoded)
    else:
        h = prepared[0] if prepared is not None else model.prepare(x, t, obs, encoded)[0]
    return h.mean(1)

