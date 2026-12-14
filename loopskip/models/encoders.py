import math

import torch
import torch.nn.functional as functional
from torch import nn


def random_crop(images, border):
    count, _, height, width = images.shape
    padded = functional.pad(images, (border,) * 4, mode="replicate")
    offsets = torch.randint(2 * border + 1, (2, count, 1, 1), device=images.device)
    rows = offsets[0] + torch.arange(height, device=images.device)[:, None]
    cols = offsets[1] + torch.arange(width, device=images.device)
    batch = torch.arange(count, device=images.device)[:, None, None]
    return padded.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)


class ObservationEncoder(nn.Module):
    def __init__(self, width, state_dim, vocab, words, views, grid, crop, pretrained, initialize):
        super().__init__()
        self.state = nn.Linear(state_dim, width)
        self.language = nn.Embedding(vocab, width, padding_idx=0)
        self.vision = None
        if views:
            from torchvision.models import ResNet18_Weights, resnet18
            from torchvision.ops import FrozenBatchNorm2d

            self.crop = crop
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            if pretrained:
                network = resnet18(weights=ResNet18_Weights.DEFAULT if initialize else None,
                                   norm_layer=FrozenBatchNorm2d)
            else:
                network = resnet18(weights=None, norm_layer=lambda size: nn.GroupNorm(16, size))
            network.layer4[0].conv1.stride = (1, 1)
            network.layer4[0].downsample[0].stride = (1, 1)
            self.vision = nn.Sequential(*list(network.children())[:-2], nn.AdaptiveAvgPool2d(grid),
                                        nn.Conv2d(512, width, 1))
        self.positions = nn.Parameter(torch.randn(1, 1 + words + views * grid**2, width) * 0.02)

    def forward(self, batch):
        inputs = [self.state(batch["state"]).unsqueeze(1), self.language(batch["words"])]
        if self.vision is not None:
            images = batch["images"]
            pixels = images.flatten(0, 1).float() / 255
            if self.training and self.crop:
                pixels = random_crop(pixels, self.crop)
            feature = self.vision((pixels - self.mean) / self.std)
            inputs.append(feature.flatten(2).transpose(1, 2).reshape(len(images), -1, feature.size(1)))
        return torch.cat(inputs, dim=1) + self.positions


class TimeEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("frequency", torch.exp(-math.log(10000) * torch.arange(64) / 64))
        self.projection = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, time):
        angles = time.float().unsqueeze(-1) * self.frequency * 1000
        return self.projection(torch.cat([angles.cos(), angles.sin()], dim=-1))
