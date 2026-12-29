"""GR1 two-stage FP32 routing. Proposals are non-empty, one invocation per B1 request."""
import hashlib
import importlib.util
import json
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'R16/src/model16.py'
SOURCE_SHA = 'd61e752580790e25da1a92e0bee7bf30c832b880aa9c5897dc59d7f5a081f23e'
E_SHA = '1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932'
WIDTH = 2 * 1536 + 4096 + 29

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def require(ok, what):
    if not ok:
        raise ValueError(what)

# Only the pure algebra, candidate order and projection are imported. No R16 artifacts.
require(sha(SOURCE) == SOURCE_SHA, 'unexpected R16 model source')
spec = importlib.util.spec_from_file_location('r20_reference_model16', SOURCE)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
PATHS, PAIRS, RULE = ref.PATHS, ref.PAIRS, ref.RULE
tables, scores, gate_input, propose, decide = ref.tables, ref.scores, ref.gate_input, ref.propose, ref.decide

def selector(pair=True):
    require(pair is True, 'GR1 requires pair residuals')
    return nn.Sequential(nn.Linear(WIDTH, 256), nn.SiLU(), nn.Linear(256, 128),
                         nn.SiLU(), nn.Linear(128, 22)).float()

def gate():
    return nn.Sequential(nn.Linear(WIDTH + 8, 64), nn.SiLU(), nn.Linear(64, 1)).float()

def _one(x):
    require(x.device.type == 'cpu' and x.dtype == torch.float32 and x.shape == (1, WIDTH),
            'expected CPU FP32 B1 feature')
    require(torch.get_num_threads() == 1, 'CPU B1 deployment requires torch.set_num_threads(1)')
    require(torch.isfinite(x).all(), 'nonfinite feature')

class Router(nn.Module):
    def __init__(self, pkg):
        super().__init__()
        self.selector = selector()
        self.gate = gate()
        self.selector.load_state_dict(pkg['selector'])
        self.gate.load_state_dict(pkg['gate'])
        for key in ('mean', 'std', 'mu', 'sd', 'X', 'P'):
            self.register_buffer(key, pkg[key])

    @torch.inference_mode()
    def details(self, x):
        _one(x)
        with torch.autocast('cpu', enabled=False):
            z = (x - self.mean) / self.std
            a = scores(self.selector(z), self.X, self.P)
            u, best, gap = propose(a)
            features = gate_input(z, u, best, gap, self.X, self.mu, self.sd)
            h = self.gate[1](self.gate[0](features))
            value = self.gate[2](h)[:, 0]
            route = decide(u, value)
            require(torch.isfinite(h).all(), 'nonfinite gate hidden')
            return dict(scores=a, u=u, score=best, gap=gap, gate=value, h=h, route=route)

    def forward(self, x):
        return self.details(x)['route']

def load_router(path, device='cpu'):
    require(torch.device(device).type == 'cpu', 'R20 deploys the FP32 router on CPU')
    path = Path(path)
    info = json.loads(path.with_suffix('.json').read_bytes())
    if info['test']:
        require(path.resolve().is_relative_to(ROOT/'tmp'), 'test checkpoint outside sandbox')
    require(info['threshold'] == 0. and info['rule'] == RULE, 'router rule')
    require(sha(path) == info['sha256'] and sha(__file__) == info['router_code'], 'router file signature')
    require(info['E_sha256'] == E_SHA and info['R16_source_sha256'] == SOURCE_SHA, 'wrong backbone or source')
    require(sha(path.parent.parent/'plans/protocol.json') == info['protocol_sha256'], 'protocol drift')
    pkg = torch.load(path, map_location='cpu', weights_only=True)
    require(pkg['signature'] == info['signature'] and pkg['rule'] == RULE and pkg['pair'] is True and
            pkg['paths'] == PATHS and pkg['pairs'] == PAIRS, 'router metadata')
    require(pkg['mean'].shape == pkg['std'].shape == (WIDTH,) and pkg['mu'].shape == pkg['sd'].shape == (2,),
            'feature statistics shape')
    require((pkg['std'] >= 1e-6).all() and (pkg['sd'] >= 1e-6).all(), 'standard deviation')
    for name, value in zip(('X', 'P'), tables()):
        require(torch.equal(pkg[name], value), 'candidate table mismatch')
    with torch.random.fork_rng(devices=[]):
        model = Router(pkg)
    require(all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in model.state_dict().values()),
            'invalid router tensors')
    return model.eval().requires_grad_(False)
