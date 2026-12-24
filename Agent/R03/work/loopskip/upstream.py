import sys
from pathlib import Path

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "third_git"
LOOPED_DIT_SRC = SOURCES / "Looped-DiT"
LOOPED_WAM_SRC = SOURCES / "LoopedWAM/src"


def ensure_loopedwam_path() -> Path:
    if not LOOPED_WAM_SRC.is_dir():
        raise RuntimeError("Missing third_git/LoopedWAM/src; run `bash init_workspace.sh core` first")
    src = str(LOOPED_WAM_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)
    return LOOPED_WAM_SRC


def _builtin_exclusive_self_attention(output: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    direction = F.normalize(value.float(), dim=-1)
    projected = (output.float() * direction).sum(dim=-1, keepdim=True) * direction
    return (output.float() - projected).to(output.dtype)


def _builtin_deep_supervision_weights(num_loops: int, scheme: str = "final_plus_mean") -> list[float]:
    if num_loops < 1:
        raise ValueError("num_loops must be positive")
    if scheme == "final_only":
        return [0.0] * (num_loops - 1) + [1.0]
    if scheme == "final_plus_mean":
        if num_loops == 1:
            return [1.0]
        w = 1.0 / (num_loops - 1)
        return [w] * (num_loops - 1) + [1.0]
    if scheme == "uniform":
        return [1.0 / num_loops] * num_loops
    if scheme == "exponential":
        raw = [float(2**i) for i in range(num_loops)]
        total = sum(raw)
        return [2.0 * v / total for v in raw]
    raise ValueError(f"Unknown deep supervision weighting scheme: {scheme!r}")


class _BuiltinNormalizer:
    std_reg = 1e-8
    range_tol = 1e-4

    def __init__(self, stats: dict, mode: str):
        if mode == "z-score":
            self.scale = 1.0 / (stats["std"] + self.std_reg)
            self.offset = -stats["mean"] / (stats["std"] + self.std_reg)
        elif mode == "min/max":
            low, high = stats["min"].clone(), stats["max"].clone()
            span = high - low
            ignore = span < self.range_tol
            span[ignore] = 2.0
            self.scale = 2.0 / span
            self.offset = -1.0 - self.scale * low
            self.offset[ignore] = 0.0 - low[ignore]
        else:
            raise ValueError(f"Unknown normalization mode {mode!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x * self.scale + self.offset, -5.0, 5.0)

    def backward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.offset.to(x.device)) / self.scale.to(x.device)


if LOOPED_DIT_SRC.is_dir():
    sys.path.insert(0, str(LOOPED_DIT_SRC))
    try:
        from looped_dit.diffusion import deep_supervision_weights as _upstream_dsw
        from looped_dit.model import exclusive_self_attention
    finally:
        sys.path.remove(str(LOOPED_DIT_SRC))

    def deep_supervision_weights(num_loops: int, scheme: str = "final_plus_mean"):
        if scheme == "final_only":
            return [0.0] * (num_loops - 1) + [1.0]
        return _upstream_dsw(num_loops, scheme)
else:
    exclusive_self_attention = _builtin_exclusive_self_attention
    deep_supervision_weights = _builtin_deep_supervision_weights

if LOOPED_WAM_SRC.is_dir():
    sys.path.insert(0, str(LOOPED_WAM_SRC))
    try:
        from loopedwam.data.normalizer import Normalizer
    finally:
        sys.path.remove(str(LOOPED_WAM_SRC))
else:
    Normalizer = _BuiltinNormalizer


__all__ = [
    "ROOT",
    "LOOPED_WAM_SRC",
    "Normalizer",
    "deep_supervision_weights",
    "ensure_loopedwam_path",
    "exclusive_self_attention",
]
