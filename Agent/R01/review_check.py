"""Post-run family-wise interval and paired sign-flip sensitivity. Diagnostic only."""
from pathlib import Path
import numpy as np,csv
R=Path(__file__).resolve().parent
rows=[r for r in csv.DictReader((R/'paired_windows.csv').open()) if r['split']=='test']
ep=np.array([int(r['ep']) for r in rows]);g=np.unique(ep)
assert len(g)==40 and len(rows)==80
a,b,c,d=[np.array([float(r[n+'_mse']) for r in rows]) for n in 'ABCD']
ds=np.stack([c-a,d-b,b-a,d-c,d-c-b+a,d-a],axis=1)
blocks=np.array([ds[ep==j].mean(0) for j in g])
rng=np.random.default_rng(151202)
draws=[];tails=np.zeros(6,int)
for i in range(100):
    draws.append(blocks[rng.integers(40,size=(1000,40))].mean(1))
    perm=(2*rng.integers(2,size=(1000,40))-1)@blocks/40
    tails+=(np.abs(perm)>=abs(blocks.mean(0))).sum(0)
v=np.concatenate(draws)
print('contrast,mean,bonf_lo,bonf_hi,sign_flip_p,adjusted')
for j,name in enumerate(['CA','DB','BA','DC','interaction','DA']):
    low,high=np.quantile(v[:,j],[.025/6,1-.025/6])
    p=(tails[j]+1)/100001
    print(name,blocks[:,j].mean(),low,high,p,min(p*6,1),sep=',')
