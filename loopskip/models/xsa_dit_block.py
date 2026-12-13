"""AdaLN-Zero block. XSA formulation follows Looped-DiT (see THIRD_PARTY.md)."""
import torch
from torch import nn
from torch.nn import functional as F


def exclusive_self_attention(out, value):
    direction = F.normalize(value.float(), dim=-1)
    projected = (out.float() * direction).sum(-1, keepdim=True) * direction
    return (out.float() - projected).to(out.dtype)


class DiTBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4, use_xsa=False, lora_rank=0):
        super().__init__()
        self.heads = heads
        self.use_xsa = use_xsa
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(approximate="tanh"), nn.Linear(dim * mlp_ratio, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        self.lora_rank = lora_rank
        if lora_rank:
            self.lora_down = nn.ModuleList([nn.Linear(dim, lora_rank, bias=False) for _ in range(3)])
            self.lora_up = nn.ModuleList([nn.Linear(lora_rank, dim, bias=False) for _ in range(3)])
            for up in self.lora_up:
                nn.init.zeros_(up.weight)

    def forward(self, x, condition, loop=0):
        s1, c1, g1, s2, c2, g2 = self.ada(condition).unsqueeze(1).chunk(6, -1)
        u = self.norm1(x) * (1 + c1) + s1
        b, n, d = u.shape
        q, k, v = self.qkv(u).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        if self.use_xsa:
            y = exclusive_self_attention(y, v)
        y = y.transpose(1, 2).reshape(b, n, d)
        x = x + g1 * self.proj(y)
        x = x + g2 * self.mlp(self.norm2(x) * (1 + c2) + s2)
        if self.lora_rank and loop > 0:
            x = x + self.lora_up[loop - 1](self.lora_down[loop - 1](u)) / self.lora_rank
        return x

