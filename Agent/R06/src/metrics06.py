"""Measure Frobenius inner products of adapter updates without forming full-size matrices."""
import itertools,torch
from model06 import TARGETS,LoRA

GROUPS=['4-9','10-15','16-21','22-27']
PAIRS=list(itertools.combinations(range(4),2))

@torch.no_grad()
def gram(layers):
    a=torch.stack([m.A.detach() for m in layers])
    b=torch.stack([m.B.detach() for m in layers])
    # <Bi Ai, Bj Aj> = sum_rs (Bi^T Bj)rs (Ai Aj^T)rs
    aa=a[:,None] @ a[None].transpose(-1,-2)
    bb=b[:,None].transpose(-1,-2) @ b[None]
    return (aa*bb).sum((-1,-2))

def describe(g):
    n=g.diag().clamp_min(0).sqrt()
    cos=g/(n[:,None]*n[None,:]).clamp_min(1e-30)
    return dict(norms=dict(zip(GROUPS,n.tolist())),cosine={f'{GROUPS[i]}/{GROUPS[j]}':float(cos[i,j]) for i,j in PAIRS})

@torch.no_grad()
def divergence(net):
    result={}
    for name,expert in [('video',net.video),('action',net.action)]:
        mats=[]
        for offset in range(6):
            blocks=[expert.blocks[3+6*g+offset] for g in range(4)]
            mats.append(sum(gram([b.get_submodule(t) for b in blocks]) for t in TARGETS))
        result[name]=describe(torch.stack(mats).sum(0).double().cpu())
    return result

@torch.no_grad()
def loopstats(net):
    norms=sum(gram([m])[0,0] for m in net.loras().values()).clamp_min(0).sqrt()
    loop=net.loop
    beta=loop.b2.sigmoid()
    return dict(beta2_mean=beta.mean().item(),beta2_std=beta.std(unbiased=False).item(),norm_B_re=loop.B_re.weight.norm().item(),
                norm_e2=loop.e2.norm().item(),norm_loop_lora=norms.item())

