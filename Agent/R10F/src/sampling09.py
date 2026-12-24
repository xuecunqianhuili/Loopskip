"""128 positions per step, eight canonical R08 lanes. GPU count changes only lane ownership."""
from common import *
import torch,numpy as np,time
from data08 import window_noise,transfer
from loopedwam.data.plans import elastic_batches
P=OUT/'plans'
SAMPLE=P/'sampler.pt'
META=P/'sampler.json'
def eps(step,lane):
    g=torch.Generator(device='cpu').manual_seed(0x20900000+SEED+step*8+lane)
    return torch.randn((16,8,7),generator=g,dtype=torch.float32)
def fingerprint(*xs):
    h=hashlib.sha256()
    for t in xs:h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()
def build():
    if META.exists():
        assert digest(SAMPLE)==read(META)['sha256']
        return
    tic=time.monotonic()
    ids=torch.empty((STEPS,8,16),dtype=torch.long)
    for epoch in range(3):
        sl=slice(epoch*PER_EPOCH,(epoch+1)*PER_EPOCH)
        for lane in range(8):
            ids[sl,lane]=torch.tensor(list(elastic_batches(SIZE,16,8,lane,SEED,epoch)))
        z=ids[sl].flatten()
        assert torch.equal(z[z>=0].sort().values,torch.arange(SIZE))
        assert (z[-47:]==-1).all() and (z[:-47]>=0).all()
    choice=torch.randint(4,(STEPS,8,4),generator=torch.Generator().manual_seed(SEED))
    d=dict(ids=ids,choice=choice)
    tmp=SAMPLE.with_suffix('.tmp')
    torch.save(d,tmp)
    tmp.replace(SAMPLE)
    SAMPLE.chmod(0o400)
    probes=torch.randperm(PER_EPOCH-1,generator=torch.Generator().manual_seed(SEED))[:16].add(1).tolist()
    hashes=[]
    for i in range(STEPS):
        row=[]
        for lane in range(8):
            idx=ids[i,lane]
            noise,u=window_noise(idx.tolist(),i//PER_EPOCH)
            row.append(fingerprint(idx,noise,u,choice[i,lane],eps(i+1,lane)))
        hashes.append(row)
    save(META,dict(sha256=digest(SAMPLE),seed=SEED,steps=STEPS,positions=128,virtual_lanes=8,micro=16,
        calibration_steps=probes,gradient_probe=probes[0],groups=['C','F'],epoch_tail=81,pad=47,
        augmentation='none',choice_values=[8,5,4,2],sc_positions_per_lane=[0,1,2,3],
        main_source=digest(OUT/'src/data08.py'),aux_source=digest(Path(__file__)),lane_sha256=hashes,
        step_sha256=list(map(canonical,hashes)),seconds=time.monotonic()-tic))
    print(digest(META),probes)
class Sampler:
    def __init__(self,device):
        from data08 import Frames
        from future09 import Future
        self.info=read(META)
        assert digest(SAMPLE)==self.info['sha256']
        self.plan=torch.load(SAMPLE,weights_only=True,map_location='cpu')
        self.ds=Frames()
        self.future=Future(self.ds)
        self.device=device
        self.text=self.ds.context(device)
    def batch(self,step,lane):
        i=step-1
        idx=self.plan['ids'][i,lane]
        b=self.ds[i//PER_EPOCH,idx.tolist()]
        y,mask=self.future.targets(idx.tolist())
        b.update(choice=self.plan['choice'][i,lane],aux_noise=eps(step,lane),future_mask=mask,delta=y)
        assert not (mask & (~b['valid']|b['pad'].any(1))).any()
        h=fingerprint(idx,b['noise'],b['u'],b['choice'],b['aux_noise'])
        assert h==self.info['lane_sha256'][i][lane]
        return transfer(b,self.text,self.device)
    def counts(self,step):
        ids=self.plan['ids'][step-1].flatten()
        return int((ids>=0).sum()),int(self.future.targets(ids.tolist())[1].sum())
if __name__=='__main__':build()
