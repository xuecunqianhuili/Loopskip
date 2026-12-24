import torch
from torch import nn

from .encoders import ObservationEncoder, TimeEncoder
from .xsa_dit_block import DiTBlock


SKIPS = ((), (5, 9), (3, 5, 7, 9, 11))
DEPTHS = (2, 4, 7, 12, 22, 32, 42)
REGIMES = {"elastic": tuple(range(7)), "static2": (0,), "static12": (3,), "static42": (6,)}


class ElasticDiT(nn.Module):
    def __init__(self, state_dim, action_dim, vocab, words, views, width=512, heads=8, horizon=16,
                 grid=4, xsa=True, rank=0, regime="elastic", crop=4, pretrained=False, qk_norm=False,
                 initialize=True):
        super().__init__()
        self.regime = regime
        self.rank = rank
        self.gears = REGIMES[regime]
        self.horizon = horizon
        self.action_dim = action_dim
        self.encoder = ObservationEncoder(width, state_dim, vocab, words, views, grid, crop, pretrained, initialize)
        self.action = nn.Linear(action_dim, width)
        self.positions = nn.Parameter(torch.randn(1, horizon, width) * 0.02)
        self.time = TimeEncoder(width)
        self.prelude = DiTBlock(width, heads, qk_norm=qk_norm)
        self.coda = DiTBlock(width, heads, qk_norm=qk_norm)
        self.gear_embedding = nn.Parameter(torch.randn(7, width) * 0.02)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, action_dim))
        if regime != "static2":
            loops = 1 if regime == "static12" else 4
            self.loop_embedding = nn.Parameter(torch.randn(loops, width) * 0.02)
            self.core = nn.ModuleList(DiTBlock(width, heads, xsa, rank if loops > 1 else 0, qk_norm=qk_norm)
                                      for _ in range(10))

    def block_flops(self, gear):
        length = self.encoder.positions.size(1) + self.horizon
        width = self.positions.size(-1)
        dense = 2 * ((12 * length + 6) * width**2 + 2 * length**2 * width)
        adapter = 4 * length * width * self.rank
        return dense * DEPTHS[gear] + adapter * max(0, DEPTHS[gear] - 12)

    def begin(self, observation, noisy, time):
        condition = self.time(time)
        tokens = torch.cat([observation, self.action(noisy) + self.positions], dim=1)
        return self.prelude(tokens, condition), condition

    def decode(self, hidden, condition, gear):
        output = self.coda(hidden, condition + self.gear_embedding[gear])
        return self.readout(output[:, -self.horizon:])

    def recurrent(self, hidden, condition, loops, all_exits):
        exits = {}
        for iteration in range(loops):
            modulation = condition + self.loop_embedding[iteration]
            for block in self.core:
                hidden = block(hidden, modulation, iteration)
            if all_exits or iteration + 1 == loops:
                exits[iteration + 3] = self.decode(hidden, condition, iteration + 3)
        return exits

    def tail(self, hidden, condition, gear):
        if gear not in self.gears:
            raise ValueError(f"Gear {gear} not trained for {self.regime}")
        if gear >= 3:
            return self.recurrent(hidden, condition, gear - 2, False)[gear]
        for layer in SKIPS[gear]:
            hidden = self.core[layer - 2](hidden, condition + self.loop_embedding[0])
        return self.decode(hidden, condition, gear)

    def all_gears(self, hidden, condition):
        if self.regime != "elastic":
            raise ValueError("Oracle requires an elastic checkpoint")
        outputs = self.recurrent(hidden, condition, 4, True)
        outputs.update({gear: self.tail(hidden, condition, gear) for gear in range(3)})
        return torch.stack([outputs[gear] for gear in self.gears], dim=1)

    def forward(self, batch, noisy, time, skip):
        hidden, condition = self.begin(self.encoder(batch), noisy, time)
        if self.regime in ("static2", "static12"):
            gear = self.gears[0]
            return {gear: self.tail(hidden, condition, gear)}
        exits = self.recurrent(hidden, condition, 4, True)
        if self.regime == "elastic":
            if skip not in range(3):
                raise ValueError(skip)
            exits[skip] = self.tail(hidden, condition, skip)
        return exits
