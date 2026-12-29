"""Frozen R21 budget heads and the independent per-episode Shuffle draw."""
from hashlib import sha256
from pathlib import Path
import json
import math

import numpy as np
import torch

BUDGETS = (39, 42, 45)
SEED = 21042
SIZE = 10000
PARENT = '2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'


def allocation(dev_counts):
    """Largest remainders, tied remainders in increasing budget order."""
    a = [int(n) for n in dev_counts]
    assert len(a) == 3 and min(a) >= 0 and sum(a) > 0
    whole, remainder = zip(*(divmod(n * SIZE, sum(a)) for n in a))
    out = list(whole)
    for i in sorted(range(3), key=lambda j: (-remainder[j], j))[:SIZE - sum(out)]:
        out[i] += 1
    assert sum(out) == SIZE
    return tuple(out)


def deck(key, counts):
    """key is the canonical suite/task_id/init_id string. First replan uses index 0."""
    assert isinstance(key, str) and key and len(counts) == 3 and sum(counts) == SIZE
    payload = json.dumps([SEED, key], separators=(',', ':'), ensure_ascii=False).encode()
    stream = np.random.Generator(np.random.PCG64(int.from_bytes(sha256(payload).digest(), 'big')))
    a = np.repeat(np.array(BUDGETS, dtype=np.int64), counts)
    stream.shuffle(a)
    return a


def decide(q39, g, q45, eta):
    """Keep ties at Standard, then prefer Fast. Dispatcher rejects -1 at its host copy."""
    assert q39.dtype == g.dtype == q45.dtype == torch.float32
    assert q39.shape == g.shape == q45.shape and g.ndim == 1
    q42 = torch.clamp_min(g, 0.)
    fast, slow = q39 + eta, q45 - eta
    finite = torch.isfinite(g) & torch.isfinite(fast) & torch.isfinite(slow)
    prefer39 = (fast > q42) & (fast >= slow)
    prefer45 = (slow > q42) & (slow > fast)
    chosen = torch.where(prefer39, 39, torch.where(prefer45, 45, 42))
    return q42, torch.where(finite, chosen, -1)


def apply_heads(weight, bias, h, g, eta):
    """Separate 64→1 FP32 affine operations keep B4 rounding identical at calibration and service."""
    assert h.dtype == torch.float32 and h.shape == (len(g), 64)
    with torch.autocast(h.device.type, enabled=False):
        q39 = torch.nn.functional.linear(h, weight[:1], bias[:1])[:, 0]
        q45 = torch.nn.functional.linear(h, weight[1:], bias[1:])[:, 0]
        q42, choice = decide(q39, g, q45, eta)
    return q39, q42, q45, choice


class Budget:
    def __init__(self, path, device):
        path = Path(path)
        info = json.loads(path.with_suffix('.json').read_bytes())
        assert info['sha256'] == sha256(path.read_bytes()).hexdigest()
        pkg = torch.load(path, map_location='cpu', weights_only=True)
        assert pkg['signature'] == info['signature'] and pkg['budget_parent'] == PARENT
        self.eta = pkg['budget_eta']
        self.counts = tuple(pkg['budget_counts'])
        assert math.isfinite(self.eta) and self.eta == info['eta'] == float(np.float32(self.eta))
        assert self.counts == tuple(info['counts']) == allocation(info['dev_counts'])
        self.weight = pkg['budget_weight'].detach().to(device)
        self.bias = pkg['budget_bias'].detach().to(device)
        assert self.weight.shape == (2, 64) and self.bias.shape == (2,)
        assert self.weight.dtype == self.bias.dtype == torch.float32
        assert torch.isfinite(self.weight).all() and torch.isfinite(self.bias).all()

    @torch.inference_mode()
    def score(self, h, g):
        return apply_heads(self.weight, self.bias, h, g, self.eta)
