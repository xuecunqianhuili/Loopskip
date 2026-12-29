"""R21C mask, exact decoders and original-slot dispatch.

Little endian code: bits 0:18 are step 1 slots 3:21, bits 18:24
are step 2 slots 3:9. All other slots are mandatory.
"""
import math
import operator
from functools import lru_cache

PHYS = (0, 1, 2) + tuple(range(3, 9)) * 4 + (9, 10, 11)
FULL = F60 = (1 << 24) - 1
P42 = 63 << 18
BS42 = 7 | (56 << 18)
EXAMPLE = (1 << 10) | (29 << 18)  # R2.5 + k={1,3,4,5} -> 13+28
OLD = frozenset({P42} | {
    code for a in range(64) if a.bit_count()==3
    for code in (a | ((63^a)<<18), (63^a)<<18, a | P42)
})
assert len(OLD)==61 and BS42 in OLD
K = tuple(sorted((k for k in range(64) if k.bit_count()>=3), key=lambda k:(k.bit_count(),k)))
assert len(K)==42 and len(K)*2**18==11_010_048
RULES = dict(version=1, score='float32', scalar='float64', layout='little-endian: a[0:18],k[18:24]',
             adaptive='strict > 0 net, fill to 3 by D descending then b ascending',
             fixed42='a by adjusted u descending then slot ascending, tied Q by popcount(k) then k ascending',
             interaction='a[0:6]*k', price='nonnegative, all tasks', final_min=3, mandatory=36)

def validate(code):
    code = operator.index(code)
    if not 0 <= code <= FULL or (code>>18).bit_count()<3:
        raise ValueError(f'illegal R21C mask {code}')
    return code

def bits(code):
    code = validate(code)
    return [(code>>i)&1 for i in range(24)]

def pack(values):
    values=list(values)
    if len(values)!=24 or any(b not in (0,1) for b in values):
        raise ValueError('expected 24 binary positions')
    return validate(sum(int(b)<<i for i,b in enumerate(values)))

def budget(code):
    return 36+validate(code).bit_count()

def full(code):
    z=bits(code)
    return [[z[:6],z[6:12],z[12:18],[1]*6],[z[18:],[1]*6,[1]*6,[1]*6]]

def slots(code):
    code=validate(code)
    return [[0,1,2]+[3+i for i in range(length) if code>>(shift+i)&1]+list(range(3+length,30))
            for shift,length in ((0,18),(18,6))]

def design(code):
    z=bits(code)
    return z+[z[i]*z[18+i] for i in range(6)]

@lru_cache(maxsize=8)
def _table(device):
    import torch
    rows = torch.tensor([[(k>>i)&1 for i in range(6)] for k in K],device=device,dtype=torch.float64)
    take = torch.tensor([6-k.bit_count() for k in K],device=device)
    return rows, take, torch.arange(18,device=device)

def _tensor(scores,price,mode):
    """No device sync. Caller must reject rows where finite is false before executing."""
    import torch
    if scores.ndim!=2 or scores.shape[1]!=30 or not scores.is_floating_point():
        raise ValueError('expected floating [N,30] router output')
    price=float(price)
    if not math.isfinite(price) or price<0:
        raise ValueError('nonfinite or negative price')
    finite=scores.isfinite().all(dim=1,keepdim=True)
    u,v,g=scores.double().split((18,6,6),dim=1)
    if mode=='Adaptive':
        d=(v-price)+torch.relu(u[:,:6]+g-price)-torch.relu(u[:,:6]-price)
        first3=d.argsort(dim=1,descending=True,stable=True)[:,:3]
        k=(d>0).scatter_(1,first3,True)
        a1=(u[:,:6]+g*k)>price
        answer=torch.cat((a1,u[:,6:]>price,k),dim=1)
    elif mode=='Fixed42':
        options, take, positions = _table(scores.device)
        g1=u[:,None,:6]+g[:,None,:]*options
        adjusted=torch.cat((g1,u[:,None,6:].expand(-1,len(K),-1)),dim=-1)
        sorted_u,order=adjusted.sort(dim=2,descending=True,stable=True)
        use=positions < take[:,None]
        q=(v[:,None,:]*options).sum(-1)+(sorted_u*use).sum(-1)
        choice=q.argmax(1)
        a=torch.zeros_like(adjusted,dtype=torch.bool).scatter_(2,order,use.expand_as(order))
        aa=a.gather(1,choice[:,None,None].expand(-1,1,18)).squeeze(1)
        answer=torch.cat((aa,options.index_select(0,choice).bool()),dim=1)
    else:
        raise ValueError(f'unknown decoder: {mode}')
    return answer,finite

def decode(scores,price=0.,mode='Adaptive'):
    answer,finite=_tensor(scores,price,mode)
    if not finite.all().item():
        raise ValueError('nonfinite router output')
    return answer

def dispatch(ids,active,row_masks):
    """R21B B4 union generalized to 18+6 positions. Never move or refill a row."""
    if len(ids) not in (1,4) or not active or list(active)!=sorted(set(active)) or min(active)<0 or max(active)>=len(ids):
        raise ValueError('invalid active slots')
    union=0
    for i in active:
        union |= validate(ids[i])
    masks={}
    if len(ids)==4 and (len(active)<4 or not all(x==union for x in ids)):
        for j,(shift,length) in enumerate(((0,18),(18,6))):
            for b in range(length):
                rows=sum(1<<i for i in active if (ids[i]>>(shift+b))&1)
                if rows not in (0,15):
                    masks[j,b+3]=row_masks[rows]
    order=slots(union)
    return order, [[(s,PHYS[s]) for s in row[3 if j==0 else 0:]] for j,row in enumerate(order)], masks
