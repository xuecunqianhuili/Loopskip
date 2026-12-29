"""IDs 0..20 retain R17 ordering. Fast and Slow always retain the proposal."""
from evalproto import PATHS,LOGICAL,Counter,PHYS,canonical
def path(a,b):
    return [[0,1,2]+[k+2 for k in sorted(u)]+list(range(start,30)) for u,start in ((a,21),(b,9))]
FULL=set(range(1,7))
LOGICAL21=LOGICAL+[path([],FULL-set(u)) for u in PATHS[1:]]+[path(u,FULL) for u in PATHS[1:]]
assert len(set(map(canonical,LOGICAL21)))==61
MASKS=[]
for i,s in enumerate(LOGICAL21):
    a,b=[sum(1<<(k-3) for k in row if 3<=k<=8) for row in s]
    MASKS.append((a,b))
    idx=(i-1)%20+1 if i else 0
    d=-1 if 21<=i<=40 else int(i>40)
    assert sum(map(len,s))==36+a.bit_count()+b.bit_count()==42+3*d
    counts=Counter(PHYS[k]-2 for k in sum(s,[]) if 3<=k<=26)
    assert all(counts[k]==5+d*(k in PATHS[idx]) for k in FULL)
    if d:
        op=set.intersection if d<0 else set.union
        assert s==[sorted(op(set(x),set(y))) for x,y in zip(LOGICAL[0],LOGICAL[idx])]
def dispatch(ids,active,row_masks):
    from dynamic16 import plan
    assert len(ids) in (1,4) and active and sorted(set(active))==active
    assert all(0<=ids[i]<61 for i in active)
    if len(ids)==1 or (len(active)==4 and len(set(ids))==1):
        return (*plan(*MASKS[ids[0]]),{})
    masks={};union=[0,0]
    for j in (0,1):
        for k in range(6):
            rows=sum(1<<i for i in active if MASKS[ids[i]][j]>>k&1)
            if rows:
                union[j]|=1<<k
                if rows!=15:masks[j,k+3]=row_masks[rows]
    return (*plan(*union),masks)
