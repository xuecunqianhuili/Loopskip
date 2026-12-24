from common import *
import csv,torch,numpy as np
from data08 import Frames,transfer,window_noise
from sampling09 import eps,fingerprint,elastic_batches
import future09 as future
R9=OUT.parent/'R09';R10=OUT.parent/'R10'
P=OUT/'plans';START=6510;END=10850;SPAN=END-START
F3=R9/'checkpoints/F/step_06510.pt'
def connect():
    s=read(C/'future_cpu.json')
    assert digest(C/'future_cpu.json')==digest(R9/'checks/future_cpu.json')
    actual=future.stamp()
    for key,h in s['signed']['code'].items():
        assert digest(key)==h and actual[key.replace(str(R9)+'/',str(OUT)+'/')]==h,key
    future.feature_path=R9/'cache/pooled.npy';future.map_path=R9/'cache/mapping.npz'
    future.stamp=lambda:s['signed']['code']
    return s
def data():
    spec=connect()
    ds=Frames();f=future.Future(ds,initial=spec)
    return ds,f
def plan():
    ds,f=data()
    spec=read(C/'future_cpu.json')
    assert spec['valid']==264017
    future.check_boundaries(ds,f)
    assert (f.target>=0).sum()==264017 and f.target.shape[0]==277713
    h=read(P/'stream.json')
    for p in ['stream.json','stream.pt','waves.json']:assert digest(P/p)==digest(R10/'plans'/p)
    assert digest(P/'waves.json')==digest(R9/'plans/waves.json')
    assert h['prefix']==digest(R9/'plans/sampler.pt') and h['stream']==digest(P/'stream.pt')
    ref=torch.load(R9/'plans/sampler.pt',map_location='cpu',weights_only=True)
    nxt=torch.load(P/'stream.pt',map_location='cpu',weights_only=True)
    allchoices=torch.randint(4,(13020,8,4),generator=torch.Generator().manual_seed(42))
    assert torch.equal(torch.cat([ref['choice'],nxt['choice']]),allchoices)
    for ep in range(5):
        ids=(ref if ep<3 else nxt)['ids'][ep%3*2170:(ep%3+1)*2170]
        for lane in range(8):
            assert torch.equal(ids[:,lane],torch.tensor(list(elastic_batches(SIZE,16,8,lane,42,ep))))
        assert torch.equal(ids.flatten()[:-47].sort().values,torch.arange(SIZE)) and ids.flatten()[-47:].eq(-1).all()
    original=read(R9/'plans/sampler.json')
    with (R9/'logs/train_F.csv').open() as fp:old=list(csv.DictReader(fp))
    with (R10/'logs/train.csv').open() as fp:rows=list(csv.DictReader(fp))[:SPAN]
    assert [r['sample_sha256'] for r in old]==original['step_sha256'] and len(rows)==SPAN
    for j in (0,original['gradient_probe']-1,START-1):
        for r in range(8):
            i=ref['ids'][j,r];noise,u=window_noise(i.tolist(),j//2170)
            assert fingerprint(i,noise,u,ref['choice'][j,r],eps(j+1,r))==original['lane_sha256'][j][r]
    details=[];cnt=[]
    for j,row in enumerate(rows):
        t=START+j+1;idx=nxt['ids'][j]
        assert t==int(row['step'])
        n=int((idx>=0).sum());nf=int(((idx>=0)&(f.target[idx.clamp_min(0)]>=0)).sum())
        assert n==int(row['valid'])==(81 if t%2170==0 else 128)
        lane=[];extra=[]
        for r in range(8):
            i=idx[r];noise,u=window_noise(i.tolist(),(t-1)//2170)
            main=fingerprint(i,noise,u,nxt['choice'][j,r])
            assert main==h['lanes'][j][r]
            lane.append(main);extra.append(fingerprint(eps(t,r)))
        assert canonical(lane)==row['sample_sha256']==h['step_sha256'][j]
        details.append(extra);cnt.append([n,nf])
    assert np.asarray(cnt).sum(0).tolist()==[555426,528034]
    save(P/'auxiliary.json',dict(aux_lanes=details,aux_steps=list(map(canonical,details)),counts=cnt))
    save(C/'sample_audit.json',dict(status='PASS',main_r10=digest(R10/'logs/train.csv'),verified=SPAN,start=START+1,end=END,valid=555426,future=528034,
        random_choice='replayed first 6510 then indexed epoch 4 and 5',auxiliary=digest(P/'auxiliary.json'),main_plan=digest(P/'stream.pt'),
        reference_probe=original['gradient_probe'],cache=spec['signature'],scale=f.scale.tolist()))
    print('Sample PASS',len(rows))
class Stream:
    def __init__(self,dev):
        self.device=dev;self.dev=dev;self.ds,self.future=data()
        self.meta=read(P/'stream.json');self.plan=torch.load(P/'stream.pt',map_location='cpu',weights_only=True)
        self.aux=read(P/'auxiliary.json');self.text=self.ds.context(dev)
        self.prefix=torch.load(R9/'plans/sampler.pt',map_location='cpu',weights_only=True)
        self.info=read(R9/'plans/sampler.json')
    def batch(self,t,r):
        j=t-START-1
        if t<=START:pl=self.prefix;j=t-1
        else:pl=self.plan;assert 0<=j<SPAN
        ids=pl['ids'][j,r];b=self.ds[(t-1)//2170,ids.tolist()]
        y,mask=self.future.targets(ids.tolist())
        b.update(choice=pl['choice'][j,r],aux_noise=eps(t,r),future_mask=mask,delta=y)
        assert not (mask&(~b['valid']|b['pad'].any(1))).any()
        x=ids,b['noise'],b['u'],b['choice']
        if t<=START:assert fingerprint(*x,b['aux_noise'])==self.info['lane_sha256'][j][r]
        else:
            assert fingerprint(*x)==self.meta['lanes'][j][r]
            assert fingerprint(b['aux_noise'])==self.aux['aux_lanes'][j][r]
        return transfer(b,self.text,self.dev)
    def counts(self,t):
        if t>START:return self.aux['counts'][t-START-1]
        idx=self.prefix['ids'][t-1].flatten()
        return int((idx>=0).sum()),int(self.future.targets(idx.tolist())[1].sum())
def split(b,micro):
    if micro==16:yield b;return
    assert micro in (8,4)
    u=micro//4
    for j in range(16//micro):
        start=j*u
        yield {k:(v[start:start+u] if k=='choice' else torch.cat([v[start:start+u],v[4+3*start:4+3*(start+u)]])) for k,v in b.items()}
if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    elif sys.argv[1]=='vae':connect();future.reencode()
