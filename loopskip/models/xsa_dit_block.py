import torch
import torch.nn.functional as functional
from torch import nn

from loopskip.upstream import exclusive_self_attention


def adapter(width, rank):
    layers = nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, width, bias=False))
    nn.init.zeros_(layers[-1].weight)
    return layers


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class DiTBlock(nn.Module):
    def __init__(self, width, heads, xsa=False, rank=0, qk_norm=False):
        super().__init__()
        if width % heads or width // heads < 2:
            raise ValueError("Invalid attention dimensions")
        self.heads = heads
        self.xsa = xsa
        head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = RMSNorm(head_dim) if qk_norm else None
        self.k_norm = RMSNorm(head_dim) if qk_norm else None
        self.projection = nn.Linear(width, width)
        self.adapters = nn.ModuleList(adapter(width, rank) for _ in range(3)) if rank else None
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(approximate="tanh"),
                                 nn.Linear(width * 4, width))
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)

    def forward(self, tokens, condition, iteration=0):
        shift, scale, gate, shift_ff, scale_ff, gate_ff = self.condition(condition).unsqueeze(1).chunk(6, -1)
        inputs = self.norm(tokens) * (1 + scale) + shift
        packed = self.qkv(inputs).unflatten(-1, (3, self.heads, -1)).transpose(1, 3)
        query, key, value = packed.unbind(2)
        if self.q_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)
        output = functional.scaled_dot_product_attention(query, key, value)
        if self.xsa:
            output = exclusive_self_attention(output, value)
        output = output.transpose(1, 2).reshape_as(tokens)
        update = self.projection(output)
        if iteration and self.adapters is not None:
            update = update + self.adapters[iteration - 1](output)
        tokens = tokens + gate * update
        return tokens + gate_ff * self.mlp(self.norm(tokens) * (1 + scale_ff) + shift_ff)
