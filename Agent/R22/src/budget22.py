"""GR1 deployment. The same CPU FP32 B1 decision is used during calibration and online."""
import hashlib
import io
import json
import math
import numbers
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PARENT = '55571bc36b030386e55745cbf3ba689398249b3ac1bf208ee98ae96894817d48'
E_SHA = '1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932'
REFERENCE_SHA = 'e7d0293607ec01126c88474aa134dc765813cfa76123aa74ce9d7350f9736694'
BUDGETS = (39, 42, 45)
SEED = 21042
SIZE = 10_000
HEADS = ROOT / 'weights/heads.pt'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def signature(obj):
    return digest(encode(obj))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def allocation(dev_counts):
    """Hamilton apportionment, equal residues broken 39, 42, 45."""
    require(len(dev_counts) == 3 and all(isinstance(n, numbers.Integral) and n >= 0 for n in dev_counts),
            'bad development request counts')
    a = [int(n) for n in dev_counts]
    total = sum(a)
    require(total > 0, 'empty development set')
    whole, residues = zip(*(divmod(n * SIZE, total) for n in a))
    counts = list(whole)
    for i in sorted(range(3), key=lambda j: (-residues[j], j))[:SIZE - sum(counts)]:
        counts[i] += 1
    return tuple(counts)


def deck(key, counts):
    """A stable R19A episode key selects a local R21 PCG64 stream, independent of action RNG."""
    require(isinstance(key, str) and key and len(counts) == 3 and sum(counts) == SIZE and
            all(isinstance(n, numbers.Integral) and n >= 0 for n in counts), 'invalid Shuffle key/counts')
    seed = int.from_bytes(hashlib.sha256(encode([SEED, key])).digest(), 'big')
    stream = np.random.Generator(np.random.PCG64(seed))
    a = np.repeat(np.array(BUDGETS, dtype=np.int64), counts)
    stream.shuffle(a)
    return a


def decide(q39, g, q45, eta):
    require(q39.dtype == g.dtype == q45.dtype == torch.float32 and q39.shape == g.shape == q45.shape
            and g.ndim == 1 and g.numel() > 0 and g.device == q39.device == q45.device == torch.device('cpu'),
            'expected CPU float32 scores')
    require(math.isfinite(eta) and abs(eta) <= np.finfo(np.float32).max, 'nonfinite eta')
    q42 = torch.clamp_min(g, 0.)
    fast, slow = q39 + float(eta), q45 - float(eta)
    require((torch.isfinite(g) & torch.isfinite(fast) & torch.isfinite(slow)).all(), 'nonfinite score')
    prefer39 = (fast > q42) & (fast >= slow)
    prefer45 = (slow > q42) & (slow > fast)
    return q42, torch.where(prefer39, 39, torch.where(prefer45, 45, 42))


@torch.inference_mode()
def apply_heads(weight, bias, h, g, eta):
    require(h.dtype == weight.dtype == bias.dtype == torch.float32 and h.device.type == 'cpu' and
            h.shape == (1, 64) and g.shape == (1,) and weight.shape == (2, 64) and bias.shape == (2,)
            and torch.get_num_threads() == 1, 'expected CPU FP32 single-thread B1')
    with torch.autocast('cpu', enabled=False):
        q39 = torch.nn.functional.linear(h, weight[:1], bias[:1])[:, 0]
        q45 = torch.nn.functional.linear(h, weight[1:], bias[1:])[:, 0]
        q42, choice = decide(q39, g, q45, eta)
    return q39, q42, q45, choice


class Budget:
    def __init__(self, path=HEADS):
        path = Path(path)
        info = json.loads(path.with_suffix('.json').read_bytes())
        data = path.read_bytes()
        require(info['sha256'] == digest(data), 'budget head digest')
        require(info['signature'] == signature({k:v for k,v in info.items() if k not in ('signature','sha256')}),
                'invalid budget manifest')
        require(info['source']['src/budget22.py'] == digest(Path(__file__).read_bytes()) and
                info['source']['plans/r21_reference.json'] == REFERENCE_SHA, 'changed budget rule')
        pkg = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        require(pkg['signature'] == info['signature'] and pkg['parent'] == info['parent'] == PARENT and
                info['E_sha256'] == E_SHA and info['domain'] == 'robocasa_gr1', 'invalid parent model')
        self.eta = pkg['eta']
        self.counts = tuple(pkg['counts'])
        self.signature = info['signature']
        require(math.isfinite(self.eta) and self.eta == info['eta'] == float(np.float32(self.eta)), 'eta digest')
        require(self.counts == tuple(info['counts']) == allocation(info['dev_counts']), 'invalid quota')
        self.weight = pkg['weight'].detach()
        self.bias = pkg['bias'].detach()
        require(self.weight.shape == (2,64) and self.bias.shape == (2,) and
                self.weight.dtype == self.bias.dtype == torch.float32 and
                torch.isfinite(self.weight).all() and torch.isfinite(self.bias).all(), 'invalid heads')
        require(digest(self.weight.numpy().tobytes() + self.bias.numpy().tobytes()) == info['heads_sha256'],
                'weight bytes changed')

    def score(self, h, g):
        return apply_heads(self.weight, self.bias, h, g, self.eta)
