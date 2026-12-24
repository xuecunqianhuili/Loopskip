import sys,numpy as np,torch
from types import SimpleNamespace as Node
from importlib import import_module
N=5
def record(obs,tr,cmd,log):
    tr.append(dict(physical_step=obs['physical_step'],**log))
    return dict(actions=cmd.copy())
s=Node(_record=record,chunk_size=10)
p=Node(steps=N,router=Node(select_gear=lambda f,*a,**k:f))
import_module("variants."+sys.argv[1]).install(p,s,{'E':10,'N':N})
for _ in range(2):
    for fast,seqs in [(False,[[0,4,3,2,6],[4,3,4,1,3]]),(True,[[1,0,2,3,1]])]:
        g=[p.router.select_gear(t,None,restrict_fast_video=fast) for t in torch.tensor(seqs).T]
        assert np.array_equal(torch.stack(g,1).numpy(),np.maximum.accumulate(seqs,axis=1))
    for fast,seq in [(False,[0,4,3,2,6]),(True,[1,0,2,3,1]),(False,[4,3,4,1,3])]:
        tr=[]
        s._record(dict(physical_step=0),tr,np.zeros((32,7)),dict(action_gears=np.maximum.accumulate(seq).tolist(),video_mode='fast12' if fast else 'full30'))
        assert tr[0]['proposed']==seq
print('grouped per-step holds, visual masks, index restoration and new planning resets OK')
