import math
import torch
from torch import nn


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(dim // 2) / (dim // 2)))
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        phases = t[:, None].float() * self.frequencies[None] * 1000
        return self.net(torch.cat([phases.cos(), phases.sin()], -1))


class ObservationEncoder(nn.Module):
    """Task/proprio tokens and optional per-view ResNet spatial tokens + cached language."""
    def __init__(self, cfg):
        super().__init__()
        self.proprio = nn.Linear(cfg.proprio_dim, cfg.hidden_dim)
        self.task = nn.Embedding(cfg.num_tasks, cfg.hidden_dim)
        self.language = nn.Linear(cfg.language_dim, cfg.hidden_dim) if cfg.language_dim else None
        self.num_views = cfg.num_views
        if cfg.num_views:
            if cfg.vision_encoder == "resnet18":
                from torchvision.models import resnet18
                net = resnet18(weights=None)
                self.vision = nn.Sequential(*list(net.children())[:-2], nn.AdaptiveAvgPool2d((2, 2)))
                channels = 512
            elif cfg.vision_encoder == "tiny":
                self.vision = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2), nn.SiLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(), nn.AdaptiveAvgPool2d((2, 2)))
                channels = 64
            else:
                raise ValueError("vision_encoder must be resnet18 or tiny")
            self.vision_projection = nn.Linear(channels, cfg.hidden_dim)
            self.visual_position = nn.Parameter(torch.randn(1, cfg.num_views * 4, cfg.hidden_dim) * 0.02)

    def forward(self, obs):
        parts = [self.proprio(obs["proprio"]).unsqueeze(1), self.task(obs["task_id"]).unsqueeze(1)]
        if self.language is not None:
            parts.append(self.language(obs["language"]).unsqueeze(1))
        if self.num_views:
            images = obs["images"]
            b, v, c, h, w = images.shape
            features = self.vision(images.reshape(b * v, c, h, w)).flatten(2).transpose(1, 2)
            features = self.vision_projection(features).reshape(b, v * 4, -1)
            parts.append(features + self.visual_position)
        return torch.cat(parts, 1)

