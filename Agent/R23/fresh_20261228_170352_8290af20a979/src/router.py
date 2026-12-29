"""R23 selector, fixed-depth gate and observation-conditioned budget controller.

Only the current feature vector reaches these modules. The proposal survives
rejection by the fixed-depth gate so either outer budget can still use it.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import one_hot

from policy_routes import U

WORK = Path(os.environ['WORK']).resolve()
RID = os.environ['RUN_ID']
DIMS = (1536,4096,14)
BUDGETS = (39,42,45)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1<<20), b''):
            h.update(data)
    return h.hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def sources():
    names = ['src/'+k+'.py' for k in ('router','policy_routes','policy_r23','policy_t5')]
    names += ['plans/'+k for k in ('protocol.json','policy.sha256','wan.sha256')]
    return {k:digest(WORK/k) for k in names}


def check_path(path):
    p = Path(path)
    if not p.is_absolute() or not p.resolve().is_relative_to(WORK):
        raise ValueError(f'expected absolute path in WORK: {p}')
    if RID != 'R23_'+WORK.name.removeprefix('fresh_') or Path(__file__).resolve() != WORK/'src/router.py':
        raise ValueError('wrong WORK or run ID')
    return p.resolve()


class Modalities(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Linear(d,w), nn.LayerNorm(w), nn.SiLU())
            for d,w in zip(DIMS,(24,24,16))])

    def forward(self, x):
        return torch.cat([f(a) for f,a in zip(self.branches,x.split(DIMS,-1))], dim=-1)


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = Modalities()
        self.head = nn.Sequential(nn.Dropout(.15), nn.Linear(64,48), nn.SiLU(), nn.Linear(48,40))

    def forward(self, x):
        return self.head(self.features(x)).chunk(2,dim=-1)


def proposal(selector, x):
    gains, logits = selector(x)
    idx = gains.argmax(-1)
    peak = gains.gather(-1,idx[:,None]).flatten()
    win = logits.gather(-1,idx[:,None]).flatten()
    gate_score = peak + .25*torch.tanh(win)
    return idx, gate_score, peak, win


def budget_inputs(selector, x, threshold):
    idx, score, peak, win = proposal(selector, x)
    gate = score > threshold
    aux = torch.cat((one_hot(idx,num_classes=20).float(), torch.stack((peak,win,gate.float()),-1)),dim=-1)
    return idx,score,gate,aux


class Budget(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = Modalities()
        self.head = nn.Sequential(nn.Dropout(.15), nn.Linear(64+23,32), nn.SiLU(), nn.Linear(32,2))

    def forward(self, x, aux):
        return self.head(torch.cat((self.features(x),aux),dim=-1))


def scores_to_budget(gains, cost):
    # All equalities go to 42 first. Double precision keeps the selected
    # calibration breakpoint stable on clean-process reload.
    left, right = gains.double().unbind(-1)
    left, right = left+cost, right-cost
    return torch.where((left<=0)&(right<=0),42,torch.where(left>=right,39,45))


def calibrate(gains):
    if not len(gains) or not torch.isfinite(gains).all():
        raise ValueError('invalid budget calibration')
    l,r = gains.double().unbind(-1)
    edges = torch.cat((-l,r,(r-l)/2)).unique(sorted=True)
    candidates = torch.cat((edges[:1]-1, edges, (edges[1:]+edges[:-1])/2, edges[-1:]+1)).sort().values
    def mean(i):
        return scores_to_budget(gains, candidates[i]).double().mean().item()
    lo,hi = 0,len(candidates)-1
    while lo<hi:
        mid = (lo+hi)//2
        if mean(mid)>42:
            lo = mid+1
        else:
            hi = mid
    # Use a single global price, with no quotas, history or per-task offsets.
    i = min((lo,max(0,lo-1)), key=lambda j: (abs(mean(j)-42), abs(candidates[j].item())))
    return candidates[i].item()


def normalize(x, stats):
    return ((x-stats['mean'])/stats['std']).clamp(-8,8)


class Router:
    def __init__(self, payload, force_budget=None, budget_cost=None):
        if force_budget is not None and force_budget not in BUDGETS:
            raise ValueError('expected one-shot 39,42,45 override for a training fork')
        self.kind = payload['kind']
        self.stats = payload['stats']
        self.threshold = float(payload['threshold'])
        self.selector = Selector().eval().requires_grad_(False)
        self.selector.load_state_dict(payload['selector'], strict=True)
        self.force_budget = force_budget
        self.cost = self.budget = None
        if self.kind == 'Adaptive':
            self.cost = float(payload['cost'] if budget_cost is None else budget_cost)
            if not math.isfinite(self.cost):
                raise ValueError('nonfinite price')
            self.budget = Budget().eval().requires_grad_(False)
            self.budget.load_state_dict(payload['budget'], strict=True)
        elif self.kind != 'Fixed42' or budget_cost is not None:
            raise ValueError('unexpected controller or price for Fixed42')

    @torch.inference_mode()
    def __call__(self, feature):
        if feature.shape != (sum(DIMS),) or feature.device.type != 'cpu' or not torch.isfinite(feature).all():
            raise ValueError('invalid router feature')
        x = normalize(feature[None].float(), self.stats)
        idx,score,gate,aux = budget_inputs(self.selector,x,self.threshold)
        u = U[idx.item()]
        fixed = 'S'+u if gate.item() else 'P42'
        gains = None
        budget = 42
        if self.budget is not None:
            g = self.budget(x,aux)
            if not torch.isfinite(g).all():
                raise ValueError('non-finite budget prediction')
            gains = g[0].tolist()
            budget = scores_to_budget(g,self.cost).item()
        override = self.force_budget
        if override is not None:
            self.force_budget = None
            budget = override
        route = {39:'F'+u,42:fixed,45:'L'+u}[budget]
        return route, dict(kind=self.kind, U=u, gate=gate.item(), gate_score=score.item(),
                           threshold=self.threshold, fixed_route=fixed, budget=budget, gains=gains,
                           cost=self.cost, force_budget=override)


def load_router(path, force_budget=None, budget_cost=None):
    path = check_path(path)
    seal = json.loads(path.with_suffix('.json').read_text())
    if seal['run_id'] != RID or seal['sha256'] != digest(path):
        raise ValueError('incorrect run or weights digest')
    payload = torch.load(path,map_location='cpu',weights_only=True)
    if payload['run_id'] != RID or payload['sources'] != sources() or seal['signature'] != payload['signature']:
        raise ValueError('inference signature mismatch')
    # Loading a Router in an environment must not advance its RNG.
    with torch.random.fork_rng(devices=[]):
        return Router(payload,force_budget,budget_cost)
