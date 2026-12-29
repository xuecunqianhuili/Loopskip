"""Use one prefill and one solver. The only additional features are available at the original decision."""
import torch
from torch.nn import functional as fn
from evalproto import D
from dynamic21 import Dynamic as Parent,Frozen
from budget21 import Budget as Prior
from bundle import spec
import numpy as np
class Policy:
    def __init__(self,case,device):
        x=spec(case)
        self.name=case;self.counts=tuple(x['counts']);self.eta=x['eta']
        self.dx=x
        if case=='R21':self.prior=Prior(x['path'],device)
        if case not in ('R17','R21'):
            v=torch.load(D/x['path'],map_location='cpu',weights_only=True)
            self.kind=v['input']
            self.layers=[(w.to(device),b.to(device),act) for w,b,act in v['layers']]
            self.select=v.get('select')
            if self.select is not None:self.select=self.select.to(device)
            assert all(t.dtype==torch.float32 and bool(torch.isfinite(t).all()) for w,b,_ in self.layers for t in (w,b))
    def score(self,p):
        h=p.h
        if self.name=='R17':
            zero=torch.zeros_like(p.gate);low=zero-1.
            return low,zero,low,torch.full_like(p.decision,42)
        if self.name=='R21':return self.prior.score(h,p.gate)
        with torch.autocast(h.device.type,enabled=False):
            if self.kind=='h':x=h
            elif self.kind=='pooled':x=p.features
            elif self.kind=='hm':
                x=torch.cat([h,p.router.X.index_select(0,p.proposal-1),
                        torch.stack((p.score,p.gap,p.gate,p.gate.abs()),dim=1)],dim=1)
            elif self.kind=='hx':x=torch.cat([h,p.features],dim=1)
            else:raise ValueError(self.kind)
            if self.select is not None:x=x.index_select(1,self.select)
            for w,b,activation in self.layers:
                x=fn.linear(x,w,b)
                if activation=='silu':x=fn.silu(x)
                elif activation=='relu':x=torch.relu(x)
                elif activation=='tanh':x=torch.tanh(x)
                elif activation=='abs':x=torch.abs(x)
                elif activation=='square':x=x.square()
                elif activation!='linear':raise ValueError(activation)
            a,c,b=x.unbind(1)
            prices=self.eta
            adj_m=a+prices;adj_p=b-prices
            good=torch.isfinite(adj_m)&torch.isfinite(c)&torch.isfinite(adj_p)
            pick=torch.where((adj_m>c)&(adj_m>=adj_p),39,torch.where(adj_p>c,45,42))
            return a,c,b,torch.where(good,pick,-1)
class Dynamic(Parent):
    def __init__(self,case):
        super().__init__('collect')
        self.policies={}
        self.switch(case)
    def switch(self,case):
        assert self.force is None and self.override is None and self.active is None
        if case not in self.policies:self.policies[case]=Policy(case,self.device)
        self.budget=self.policies[case]
        self.case=self.route=case
        self.collection=False
        self._telemetry=None
        self.collect=True
        return self
    def heads(self,timer):
        ids=Frozen.heads(self,timer)
        self.q39,self.q42,self.q45,tier=self.budget.score(self)
        if timer:timer.mark('budget')
        return torch.stack((self.proposal,ids,tier),dim=1)
