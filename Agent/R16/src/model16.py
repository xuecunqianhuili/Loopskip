"""R16. Id 0 is P42, 1..20 are lexicographic triples. Both heads stay FP32."""
from itertools import combinations
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import torch
from torch import nn

PATHS=[()]+list(combinations(range(1,7),3))
PAIRS=list(combinations(range(1,7),2))
RULE='argmax over 20 nonempty triples, first on ties. Accept iff Gate > 0'


def tables():
    X=np.array([[i in u for i in range(1,7)] for u in PATHS[1:]],dtype=np.float64)
    P=np.array([[(a in u and b in u) for a,b in PAIRS] for u in PATHS[1:]],dtype=np.float64)
    D=np.c_[np.ones(20),X]
    residual=P-D@np.linalg.pinv(D)@P
    assert np.abs(D.T@residual).max()<1e-12
    return torch.tensor(X,dtype=torch.float32),torch.tensor(residual,dtype=torch.float32)


def selector(pair):
    return nn.Sequential(nn.Linear(7176,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),
                         nn.Linear(128,22 if pair else 7)).float()


def gate():
    return nn.Sequential(nn.Linear(7184,64),nn.SiLU(),nn.Linear(64,1)).float()


def scores(raw,X,P):
    c=raw[:,:6]-raw[:,:6].mean(1,keepdim=True)
    a=raw[:,6:7]+c@X.T
    if raw.shape[1]==22:
        a=a+raw[:,7:]@P.T
    return a


def propose(a):
    # max chooses the first occurrence. topk is used only for the second value.
    first,idx=a.max(dim=1)
    second=torch.topk(a,2,dim=1,sorted=True).values[:,1]
    gap=first-second
    torch._assert_async(torch.isfinite(a).all()&torch.isfinite(gap).all(),'R16 Selector nonfinite')
    return idx+1,first,gap


def gate_input(z,uid,score,gap,X,mu,sd):
    return torch.cat((z,X.index_select(0,uid-1),(torch.stack((score,gap),1)-mu)/sd),1)


def decide(uid,raw):
    torch._assert_async(torch.isfinite(raw).all(),'R16 Gate nonfinite')
    return torch.where(raw>0,uid,0)


class Router(nn.Module):
    def __init__(self,pkg):
        super().__init__()
        self.selector=selector(pkg['pair'])
        self.gate=gate()
        for key in ('selector','gate'):
            getattr(self,key).load_state_dict(pkg[key])
        for key in ('mean','std','mu','sd','X','P'):
            self.register_buffer(key,pkg[key])

    def normalize(self,x):
        return (x.float()-self.mean)/self.std

    def propose(self,z):
        return propose(scores(self.selector(z),self.X,self.P))

    def accept(self,z,uid,score,gap):
        x=gate_input(z,uid,score,gap,self.X,self.mu,self.sd)
        return self.gate(x)[:,0]

    def decide(self,uid,gate_raw):
        return decide(uid,gate_raw)

    @torch.inference_mode()
    def forward(self,x):
        with torch.autocast(device_type=x.device.type,enabled=False):
            z=self.normalize(x)
            u,first,gap=self.propose(z)
            return self.decide(u,self.accept(z,u,first,gap))


def load_router(path,device):
    path=Path(path)
    info=json.loads(path.with_suffix('.json').read_bytes())
    assert info['sha256']==sha256(path.read_bytes()).hexdigest()
    assert info['router_code']==sha256(Path(__file__).read_bytes()).hexdigest()
    pkg=torch.load(path,map_location='cpu',weights_only=True)
    assert pkg['rule']==RULE and pkg['paths']==PATHS and pkg['pairs']==PAIRS
    assert pkg['signature']==info['signature'] and pkg['pair']==info['pair']
    X,P=tables()
    assert torch.equal(X,pkg['X']) and torch.equal(P,pkg['P'])
    assert pkg['mean'].shape==pkg['std'].shape==(7176,) and pkg['mu'].shape==pkg['sd'].shape==(2,)
    assert (pkg['std']>=1e-6).all() and (pkg['sd']>=1e-6).all()
    with torch.random.fork_rng(devices=[]):
        m=Router(pkg)
    assert all(a.dtype==torch.float32 and torch.isfinite(a).all() for a in m.state_dict().values())
    return m.eval().requires_grad_(False).to(device)
