import torch
from torch import nn


ALLOWED = {"joint": tuple(range(7)), "state": tuple(range(7)), "skip": (0, 1, 2, 3), "loop": (3, 4, 5, 6)}


def state_features(observation, state):
    return torch.cat([observation.mean(1).float(), state], dim=1)


def joint_features(observation, hidden, state, time):
    boundary = observation.size(1)
    pooled = [hidden[:, :boundary].mean(1).float(), hidden[:, boundary:].mean(1).float()]
    return torch.cat([*pooled, state, time[:, None]], dim=1)


class DepthRouter(nn.Module):
    def __init__(self, inputs, mode="joint", width=160):
        super().__init__()
        self.mode = mode
        self.register_buffer("gears", torch.tensor(ALLOWED[mode]))
        self.layers = nn.Sequential(nn.LayerNorm(inputs), nn.Linear(inputs, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU(), nn.Linear(width, len(self.gears)))

    def forward(self, inputs):
        return self.layers(inputs)
