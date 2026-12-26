"""F5 feature-to-path mapping. Path ids follow lexicographic block triples."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import torch
from torch import nn

PATHS = [()] + list(combinations(range(1, 7), 3))
RULE = 'center six logits, stable top3 by decreasing preference then increasing block, split iff g + sum(c[top3]) > 0'
WIDTH = 7176


def mlp(binary=False):
    return nn.Sequential(nn.Linear(WIDTH,256), nn.SiLU(), nn.Linear(256,128),
                         nn.SiLU(), nn.Linear(128,1 if binary else 7)).float()


def candidates(raw, ids, triples):
    """Predict sampled nonempty triples, summing in canonical block order."""
    s = raw[:, :6]
    c = s - s.mean(dim=1, keepdim=True)
    i = triples[ids-1]
    return raw[:,6:7] + (c.gather(1, i[:,:,0]) + c.gather(1, i[:,:,1]) + c.gather(1, i[:,:,2]))


class Decision(nn.Module):
    def __init__(self):
        super().__init__()
        triples = torch.tensor(PATHS[1:], dtype=torch.long)-1
        lookup = torch.zeros(216, dtype=torch.long)
        lookup[36*triples[:,0]+6*triples[:,1]+triples[:,2]] = torch.arange(1,21)
        self.register_buffer('triples', triples, persistent=False)
        self.register_buffer('lookup', lookup, persistent=False)

    def forward(self, raw):
        s = raw[:, :6]
        c = s - s.mean(1,keepdim=True)
        # Sort by uncentered preferences to preserve exact preference ties.
        idx = s.argsort(dim=1, descending=True, stable=True)[:,:3].sort(dim=1).values
        gains = c.gather(1,idx)
        best = raw[:,6] + (gains[:,0] + gains[:,1] + gains[:,2])
        torch._assert_async(torch.isfinite(raw).all() & torch.isfinite(best).all(),
                            'R15 nonfinite router output')
        code = 36*idx[:,0]+6*idx[:,1]+idx[:,2]
        return torch.where(best > 0, self.lookup[code], 0)


class Router(nn.Module):
    def __init__(self, package):
        super().__init__()
        self.register_buffer('mean', package['mean'])
        self.register_buffer('std', package['std'])
        self.net = mlp()
        self.net.load_state_dict(package['model'])
        self.route = Decision()

    @torch.inference_mode()
    def forward(self, x):
        assert x.ndim==2 and x.shape[1]==WIDTH
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = (x.float()-self.mean)/self.std
            return self.route(self.net(z))


def load_router(path, device):
    path = Path(path)
    info = json.loads(path.with_suffix('.json').read_text())
    assert info['sha256']==sha256(path.read_bytes()).hexdigest(), 'router hash mismatch'
    assert info['router_code']==sha256(Path(__file__).read_bytes()).hexdigest()
    pkg = torch.load(path, map_location='cpu', weights_only=True)
    assert pkg['signature']==info['signature'] and pkg['config']['binary'] is False
    assert pkg['paths']==PATHS and pkg['rule']==RULE
    assert pkg['mean'].shape==pkg['std'].shape==(WIDTH,) and (pkg['std']>=1e-6).all()
    for t in [pkg['mean'],pkg['std'],*pkg['model'].values()]:
        assert t.dtype==torch.float32 and torch.isfinite(t).all()
    with torch.random.fork_rng(devices=[]):
        model = Router(pkg)
    return model.eval().requires_grad_(False).to(device)
