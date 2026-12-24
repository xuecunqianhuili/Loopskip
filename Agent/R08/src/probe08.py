from common import *
import torch
from data08 import transfer

@torch.no_grad()
def probe(net,ema,ds,text,device,epoch):
    # Use a meta skeleton referencing EMA storages. Never swap DDP parameters.
    from model08 import Policy
    with torch.device('meta'):
        view=Policy()
    view.load_state_dict(ema,strict=True,assign=True)
    view.video.freqs=net.video.freqs
    view.action.freqs=net.action.freqs
    view.eval().requires_grad_(False)
    path=OUT/'probes_convergence.json'
    ids=read(C/'windows.json')['indices']
    data=read(path) if path.exists() else dict(name='IN_DIST_PROBE',indices=ids,epochs={})
    assert len(ids)==80 and data['indices']==ids
    err={2:[],5:[]}
    for i in range(0,80,4):
        b=transfer(ds[0,ids[i:i+4]],text,device)
        assert not b['pad'].any()
        b['noise']=torch.randn(1,8,7,generator=torch.Generator().manual_seed(42)).expand(4,-1,-1).contiguous().to(device)
        for n in err:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=view.rollout(b,n)
            err[n].append(ds.a.backward(y)-ds.a.backward(b['action']))
    row={}
    for n,vals in err.items():
        z=torch.cat(vals).double()
        assert torch.isfinite(z).all() and z.shape==(80,8,7)
        row[f'N{n}']={name:dict(l1=x.abs().mean().item(),mse=x.square().mean().item())
             for name,x in zip(('translation','rotation','gripper'),z.split([3,3,1],dim=-1))}
        save(C/f'probe_ep{epoch}_N{n}.json',dict(indices=ids,physical_error=z.tolist()))
    data['epochs'][str(epoch)]=row
    save(path,data)
