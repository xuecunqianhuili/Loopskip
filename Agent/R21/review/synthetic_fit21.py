"""Round-trip on simulated targets and CPU. All transient artifacts stay in R21/tmp."""
import fit21 as f
import tempfile
from pathlib import Path
import numpy as np, torch
from unittest.mock import patch
print('SYNTHETIC CPU UNIT TEST ONLY. Outputs below are temporary and never deployed.')
rng=np.random.default_rng(21)
n=7680
split=np.where(np.arange(n)<5760, 'train','dev')
root=np.arange(n)//3
t=np.where(root<1920, root//48, (root-1920)//16)
h=rng.standard_normal((n,64)).astype(np.float32)
old=f.model16.load_router(f.R17,'cpu')
g=old.gate[2](torch.from_numpy(h))[:,0].numpy()
d=dict(split=split, root_key=root.astype(str), suite=(t//10).astype(str), task=t%10, wave=root//4,slot=root%4,
       step=np.arange(n)%3*8, branch_key=np.arange(n).astype(str), plans=rng.integers(1,12,n), g=g,h=h,
       u=rng.integers(1,21,n), q=np.where(root<1920,1./5760,1./1920),
       **{'R_'+k:rng.binomial(1,.97,n) for k in 'ABFS'})
def cpu_replay(d, solution=None, deployed=False):
    x=torch.from_numpy(d['h'])
    gate=torch.from_numpy(d['g'])
    if deployed:
        a,b,c,choice=f.Budget(f.MODEL,'cpu').score(x,gate)
    else:
        a,b,c,choice=f.apply_heads(*f.heads(solution['raw32']),x,gate,0.)
    return tuple(z.numpy() for z in [a,b,c]),choice.numpy(),dict(test=True)
with tempfile.TemporaryDirectory(dir=f.ROOT/'tmp') as td:
    keys=['DATA','SOL','PRED','FIT','DPL','MODEL','INFO','OFFLINE','TABLE']
    for k in keys:
        setattr(f,k,str(Path(td)/getattr(f,k)))
    f.write_npz(f.DATA,**d)
    proof={'status':'PASS','files':f.hashes([f.DATA])}
    proof['signature']=f.canonical(proof)
    f.SOURCES=[p for p in f.SOURCES if Path(p).exists()]+[f.DATA]
    real_read=f.read
    def read(path):
        if path=='checks/labels.json':return proof
        return real_read(path)
    with patch.object(f,'read',read),patch.object(f,'replay',cpu_replay),patch.object(torch.Tensor,'cuda',lambda self:self):
        f.release(*f.dataset())
        f.verify()
        f.release(*f.dataset())
        assert f.read(f.DPL)['signature']
        print('PASS temporary CPU synthetic serialization and idempotent repeat in',td)
