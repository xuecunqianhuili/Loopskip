"""Read-only CPU tests of sampling, padding, FM signs, masks and the Gram diagnostic."""
from common import *
from data06 import Frames,transfer
from model06 import FM,masked_action_loss,LoRA
from metrics06 import gram
from train06 import Batches,lr_at
from loopedwam.data.windows import Windows
from loopedwam.data.plans import elastic_noise
from probe06 import ids_for
import numpy as np,torch

def run():
    ds=Frames();w=Windows(DATA)
    assert read(STATS)==w.stats and w.size==SIZE
    ids=ids_for(ds)
    ins=[int(j) for j in w.episode_starts[::20]]
    ends=[int(j)-1 for j in w.episode_starts[1::20]]
    indices=ids+ins+ends+[-1,SIZE-1]
    text=ds.context('cpu')
    for i in range(0,len(indices),16):
        ix=indices[i:i+16]
        b=transfer(ds[3,ix],text,'cpu')
        real=[max(0,x) for x in ix]
        ref=w.batch(real)
        for k,v in [('action','action'),('pad','action_is_pad'),('proprio','proprio'),('mask','context_mask'),('context','context')]:
            assert torch.equal(b[k],ref[v]),k
        assert torch.equal(b['valid'],torch.tensor(ix)>=0)
        assert torch.equal(b['latents'].float(),ds.cache.read(real,frames=1))
        _,noise,u=elastic_noise(ix,3,42,7)
        assert torch.equal(noise,b['noise']) and torch.equal(u,b['u'])
        x=u[:,None,None]*noise+(1-u[:,None,None])*b['action']
        assert torch.allclose(FM.add_noise(b['action'],noise,b['t']),x,atol=3e-7,rtol=1e-6)
        target=FM.training_target(b['action'],noise,b['t'])
        assert torch.equal(target,b['noise']-b['action'])
        masked=masked_action_loss(target.masked_fill(b['pad'].unsqueeze(-1),1e4),target,b['pad'])
        assert masked.count_nonzero()==0
    for mb in [16,8,4,2]:
        per=[list(Batches(r,mb,0,PER_EPOCH)) for r in range(8)]
        flat=np.asarray([[i for epoch,ix in shard for i in ix] for shard in per]).reshape(8,PER_EPOCH,16).transpose(1,0,2).reshape(-1)
        assert np.array_equal(flat[:SIZE],torch.randperm(SIZE,generator=torch.Generator().manual_seed(SEED)).numpy())
        assert (flat[SIZE:]==-1).all()
    for stage,peak in [('P1',1e-4),('P2',2e-4)]:
        assert lr_at(stage,WARM)==peak and lr_at(stage,STEPS)==peak*.01
    torch.manual_seed(SEED)
    layers=[LoRA(torch.nn.Linear(127,193)).double() for _ in range(4)]
    for m in layers:torch.nn.init.normal_(m.B)
    w0=torch.stack([(m.B@m.A).flatten() for m in layers])
    gap=(gram(layers)-w0@w0.T).abs().max().item()
    assert gap<1.e-9
    note=dict(status='PASS',anchors=len(indices),first=len(ins),final=len(ends)+1,pad=True,
        normalizer_equal=True,permutation=SIZE,sentinel_padding=128*PER_EPOCH-SIZE,last_valid=SIZE%128,
        gram_max_abs=gap,probe_ids=ids,probe_label='IN_DIST_PROBE')
    save(C/'contract.json',note)
    print('PASS',len(indices),'windows',gap)

if __name__=='__main__': run()
