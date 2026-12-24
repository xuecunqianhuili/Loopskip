"""CPU supplemental check on real B4, never used for calibration or as a GPU pass."""
from policy09 import *
import data08,time
from sampling09 import fingerprint
def main():
    tic=time.monotonic()
    ds=data08.Frames()
    ids=[0,53229,120538,173433]
    b=data08.transfer(ds[0,ids],ds.context('cpu'),'cpu')
    assert len(set(int(x)//10 for x in b['labels']))==4
    b.update(choice=torch.tensor([1]),aux_noise=torch.randn(4,8,7,generator=torch.Generator().manual_seed(51)))
    def pooled(ids):
        t=ds.cache.read_bits(torch.tensor(ids)).view(torch.bfloat16).float().squeeze(2)
        return torch.stack([F.adaptive_avg_pool2d(x,(4,4)) for x in t.chunk(2,3)],1)
    b.update(delta=pooled([i+8 for i in ids])-pooled(ids),future_mask=torch.ones(4,dtype=torch.bool))
    model=Experiment()
    ps=list(model.lora.values())
    hs=list(model.head.parameters())
    tr={}
    a,f,_=model(b,'F',1.,tr)
    print('forward',a.item(),f.item(),time.monotonic()-tic)
    adapters0=adapters(model.policy.action)
    counts={k:v.count for k,v in adapters0.items()}
    assert set(counts.values())=={16}
    def grad(loss,params):
        return torch.cat([x.flatten() for x in torch.autograd.grad(loss,params)])
    gm=grad(a,ps)
    gf=grad(f,ps+hs)
    assert gm.norm()>0 and gf[:gm.numel()].norm()>0 and gf[gm.numel():].norm()>0
    print('backward',gm.norm(),gf.norm(),time.monotonic()-tic)
    tmp={}
    _,fc,_=model(dict(b,action=b['action'].roll(1,0),delta=b['delta'].roll(1,0)),'C',1.,tmp)
    gc=torch.autograd.grad(fc,ps+hs,allow_unused=True)
    assert all(x is None for x in gc[:len(ps)]) and any(x.norm()>0 for x in gc[len(ps):])
    assert torch.equal(tmp['pred'],tr['pred']) and torch.equal(tmp['h4'],tr['h4']) and f.item()!=fc.item()
    result=dict(status='PASS',device='CPU FP32',scope='supplemental, raw pooled difference before RMS',ids=ids,
        labels=b['labels'].tolist(),h4_shape=list(tr['h4'].shape),h4_hash=fingerprint(tr['h4'].detach()),
        main=gm.norm().item(),future_lora_F=gf[:gm.numel()].norm().item(),future_lora_C=None,
        head=gf[gm.numel():].norm().item(),prediction_unchanged=True,losses=[f.item(),fc.item()],
        seconds=time.monotonic()-tic,calls_across_four_forwards=counts)
    save(C/'cpu_policy.json',result)
    print(result)
if __name__=='__main__': main()
