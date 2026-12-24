"""Continue the original R09 virtual lanes and the independent positive-d stream."""
from common import *
from data08 import Frames,transfer,window_noise
from sampling09 import eps,fingerprint,elastic_batches
import torch,numpy as np
R9=ROOT/'Agent/R09'
P=OUT/'plans'
FILE=P/'stream.pt'; INFO=P/'stream.json'
START=6510; END=13020
def generate():
    if INFO.exists():
        d=read(INFO)
        assert d['stream']==digest(FILE) and d['code']==digest(__file__)
        return
    hist=torch.load(R9/'plans/sampler.pt',map_location='cpu',weights_only=True)
    g=torch.Generator().manual_seed(42)
    first=torch.randint(4,(START,8,4),generator=g)
    assert torch.equal(first,hist['choice'])
    choices=torch.randint(4,(START,8,4),generator=g)
    assert torch.equal(torch.cat([first,choices]),torch.randint(4,(END,8,4),generator=torch.Generator().manual_seed(42)))
    ids=torch.empty((START,8,16),dtype=torch.long)
    for epoch in range(6):
        sl=slice((epoch%3)*PER_EPOCH,(epoch%3+1)*PER_EPOCH)
        for lane in range(8):
            h=torch.tensor(list(elastic_batches(SIZE,16,8,lane,SEED,epoch)))
            if epoch<3:assert torch.equal(h,hist['ids'][sl,lane])
            else:ids[sl,lane]=h
        if epoch>=3:
            flat=ids[sl].flatten()
            assert torch.equal(flat[:-47].sort().values,torch.arange(SIZE)) and (flat[-47:]==-1).all()
    tmp=FILE.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(dict(ids=ids,choice=choices),f);f.flush();os.fsync(f.fileno())
    tmp.replace(FILE)
    by_lane=[]
    for j in range(START):
        hashes=[]
        for r in range(8):
            i=ids[j,r]
            noise,u=window_noise(i.tolist(),3+j//PER_EPOCH)
            hashes.append(fingerprint(i,noise,u,choices[j,r]))
        by_lane.append(hashes)
    save(INFO,dict(stream=digest(FILE),code=digest(__file__),prefix=digest(R9/'plans/sampler.pt'),seed=SEED,verified_prefix_steps=START,
        step_sha256=[canonical(h) for h in by_lane],lanes=by_lane,valid_per_epoch=SIZE,last_valid=81,order='epoch 3..5 zero based; lane 0..7; 16 rows, SC first 4, FM last 12',auxiliary='gate only, private generator'))
    print('verified and extended',digest(INFO))

class Stream:
    def __init__(self,dev,gate=False):
        self.ds=Frames();self.dev=dev;self.text=self.ds.context(dev)
        self.meta=read(INFO)
        assert digest(FILE)==self.meta['stream']
        self.plan=torch.load(FILE,map_location='cpu',weights_only=True)
        if gate:
            import future09 as f
            # Original C observation branch for the isolation sandbox only.
            f.feature_path=R9/'cache/pooled.npy';f.map_path=R9/'cache/mapping.npz'
            spec=read(R9/'checks/future_cpu.json')
            actual=f.stamp()
            for k,h in spec['signed']['code'].items():
                assert digest(k)==h and actual[k.replace(str(R9)+'/',str(OUT)+'/')]==h
            f.stamp=lambda:spec['signed']['code']
            self.future=f.Future(self.ds,initial=spec)
    def batch(self,t,rank,aux=False):
        j=t-START-1
        assert 0<=j<START
        i=self.plan['ids'][j,rank]; ids=i.tolist()
        b=self.ds[(t-1)//PER_EPOCH,ids]
        b['choice']=self.plan['choice'][j,rank]
        assert fingerprint(i,b['noise'],b['u'],b['choice'])==self.meta['lanes'][j][rank]
        if aux:
            y,mask=self.future.targets(ids)
            b.update(aux_noise=eps(t,rank),delta=y,future_mask=mask)
        return transfer(b,self.text,self.dev)
    def count(self,t):
        return int((self.plan['ids'][t-START-1]>=0).sum())
def split(b,micro):
    if micro==16:yield b;return
    assert micro in (4,8)
    # Preserve exact logical membership of FM and SC. Do not simply split contiguous rows.
    u=micro//4
    for j in range(16//micro):
        start=j*u
        yield {k:(v[start:start+u] if k=='choice' else torch.cat([v[start:start+u],v[4+3*start:4+3*(start+u)]])) for k,v in b.items()}
if __name__=='__main__':generate()
