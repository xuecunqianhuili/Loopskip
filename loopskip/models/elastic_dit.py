from dataclasses import dataclass
from functools import partial
import torch
from torch import nn
from .encoders import ObservationEncoder, TimeEmbedding
from .xsa_dit_block import DiTBlock

# Core indices are zero-based: physical L5/L9 -> 3/7.
SKIP_INDICES = {0: (), 1: (3, 7), 2: (1, 3, 5, 7, 9)}
GEAR_DEPTHS = (2, 4, 7, 12, 22, 32, 42)


@dataclass
class ModelConfig:
    action_dim: int = 7
    proprio_dim: int = 9
    horizon: int = 16
    hidden_dim: int = 512
    heads: int = 8
    num_tasks: int = 4
    num_views: int = 0
    language_dim: int = 0
    vision_encoder: str = "resnet18"
    use_xsa: bool = True
    loop_aware: bool = True
    lora_rank: int = 0
    prelude_layers: int = 1
    coda_layers: int = 1

    def __post_init__(self):
        if self.hidden_dim % 2 or self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be even and divisible by heads")
        if min(self.action_dim, self.proprio_dim, self.horizon, self.num_tasks, self.prelude_layers, self.coda_layers) < 1:
            raise ValueError("Dimensions and fixed block counts must be positive")


class ElasticDiT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = ObservationEncoder(cfg)
        self.action_in = nn.Linear(cfg.action_dim, cfg.hidden_dim)
        self.action_position = nn.Parameter(torch.randn(1, cfg.horizon, cfg.hidden_dim) * 0.02)
        self.time = TimeEmbedding(cfg.hidden_dim)
        self.loop_embedding = nn.Parameter(torch.randn(4, cfg.hidden_dim) * 0.02) if cfg.loop_aware else None
        self.prelude = nn.ModuleList([DiTBlock(cfg.hidden_dim, cfg.heads) for _ in range(cfg.prelude_layers)])
        self.core = nn.ModuleList([DiTBlock(cfg.hidden_dim, cfg.heads, use_xsa=cfg.use_xsa, lora_rank=cfg.lora_rank) for _ in range(10)])
        self.coda = nn.ModuleList([DiTBlock(cfg.hidden_dim, cfg.heads) for _ in range(cfg.coda_layers)])
        self.head = nn.Sequential(nn.LayerNorm(cfg.hidden_dim), nn.Linear(cfg.hidden_dim, cfg.action_dim))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @property
    def depths(self):
        offset = self.cfg.prelude_layers + self.cfg.coda_layers - 2
        return tuple(d + offset for d in GEAR_DEPTHS)

    def prepare(self, x, t, obs, encoded=None):
        if encoded is None:
            encoded = self.encoder(obs)
        h = torch.cat([encoded, self.action_in(x) + self.action_position], 1)
        condition = self.time(t)
        for block in self.prelude:
            h = block(h, condition)
        return h, condition

    def loop_condition(self, condition, loop):
        return condition if self.loop_embedding is None else condition + self.loop_embedding[loop]

    def decode(self, h, condition):
        # Coda must never modify the core state used by the next loop.
        for block in self.coda:
            h = block(h, condition)
        return self.head(h[:, -self.cfg.horizon:])

    def forward_core_and_coda(self, h, condition, gear):
        if gear not in range(7):
            raise ValueError("gear must be 0..6")
        if gear < 3:
            for index in SKIP_INDICES[gear]:
                h = self.core[index](h, self.loop_condition(condition, 0), 0)
        else:
            for loop in range(gear - 2):
                c = self.loop_condition(condition, loop)
                for block in self.core:
                    h = block(h, c, loop)
        return self.decode(h, condition)

    def loop_exits(self, h, condition):
        exits = {}
        for loop in range(4):
            c = self.loop_condition(condition, loop)
            for block in self.core:
                h = block(h, c, loop)
            exits[loop + 3] = self.decode(h, condition)
        return exits

    def forward(self, x, t, obs, gear=6, deep_supervision=False, skip_gear=None):
        h, c = self.prepare(x, t, obs)
        if deep_supervision:
            exits = self.loop_exits(h, c)
            if skip_gear is not None:
                if skip_gear not in (0, 1, 2):
                    raise ValueError("skip_gear must be 0, 1 or 2")
                exits[skip_gear] = self.forward_core_and_coda(h, c, skip_gear)
            return exits
        return self.forward_core_and_coda(h, c, gear)

    def compile_gears(self, mode="reduce-overhead", backend="inductor"):
        # Gear is a Python constant; router host dispatch is outside these graphs.
        return {g: torch.compile(partial(self.forward_core_and_coda, gear=g), mode=mode,
                                 backend=backend, fullgraph=True, dynamic=False) for g in range(7)}

