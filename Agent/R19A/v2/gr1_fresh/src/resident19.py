"""R13 native BF16 T5 loader. Only frozen parameters remain resident between requests."""
import sys,torch,numpy as np
from base19 import *
import request19 as req, episodes19 as e, placement19 as proof, policy13 as p

def place(engine):
    check(engine.ep.t5=='layer-wise' and not engine.text.memo and not engine.graphs,'dirty engine')
    p.load_streaming_t5(engine.text.src,engine.ep.device,resident=True)
    params=list(engine.text.src.encoder.parameters())
    check(all(t.dtype==torch.bfloat16 and t.device==engine.ep.device and not t.requires_grad for t in params),'BF16 placement')
    engine.ep.t5='resident'
    return sum(t.element_size()*t.numel() for t in params)

class Engine(req.Engine):
    def __init__(self,d,profile=False):
        self.proof=proof.approved(d,os.environ['CUDA_VISIBLE_DEVICES'])
        super().__init__(d,profile)
        place(self)
    def predict(self,c,obs,text,*,timed=False,audit=False):
        out,meta=super().predict(c,obs,text,timed=timed,audit=audit)
        if not timed and not audit:meta.update(self.proof)
        return out,meta

def fetch(d,t):
    name=t['id'];f=e.inputs_path(d,name)
    check(sha(f)==read(f.with_suffix('.json'))['sha256'],'bad input')
    scene=signed(e.scene_path(d,name))
    check(sig(scene)==t['scene'] and scene['instruction']==t['test']['instruction'],'scene identity')
    obs={}
    with np.load(f,allow_pickle=False) as arrays:
        for key in arrays:
            part=obs;*keys,k=key.split('/')
            for k1 in keys:part=part.setdefault(k1,{})
            part[k]=arrays[key]
    check(e.raw(e.B[d],obs)==scene['initial_obs'],'first observation')
    return obs,scene['instruction']

def sample(engine,obs,text,ref):
    times=[]
    for _ in range(5):
        torch.cuda.synchronize()
        t=time.perf_counter()
        _,meta=engine.predict('P42',obs,text)
        torch.cuda.synchronize()
        times.append(time.perf_counter()-t)
        check(all(meta[k]==v for k,v in ref.items()),'placement control differs')
    engine.close()
    return times[1:]

def probe(d,dev,engine):
    u=dev['uuid'];f=proof.receipt(d,u)
    g=read(A/'checks'/d/'gates'/(u+'.json'))
    req.migration(d,dev,engine,False)
    check(g['device']==dev and g['code']==e.binding(d,'F60')['code'] and g['protocol_sha256']==sha(e.protocol(d))
          and g['weight']==model(d) and g['backend']==engine.key,'unverified placement source')
    ref=g['tests'][0]
    obs,text=fetch(d,ref)
    io=ref['test']['paths']['P42']['io']
    staged=sample(engine,obs,text,io)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    size=place(engine)
    replay={}
    for t in g['tests']:
        actual=engine.gate(*fetch(d,t))
        check(actual==t['test'],'native vs resident graph or command differs')
        replay[t['id']]=sig(actual)
    fast=sample(engine,obs,text,io)
    check(not engine.text.memo and engine.text.calls==10+3*len(CASES)*len(g['tests']),'unexpected prompt reuse')
    record=dict(status='PASS',time=now(),binding=proof.binding(d,u),input_replay=replay,
        t5_bytes=size,memo=False,calls=engine.text.calls,staged_s=staged,resident_s=fast,
        torch_peak_mib=round(torch.cuda.max_memory_reserved()/2**20),
        scope='same input and noise, throughput diagnostic only, excluded from B1 and scores')
    e.freeze(f,record)
    print(now(),proof.approved(d,u),record,flush=True)

def main(j):
    u=os.environ['CUDA_VISIBLE_DEVICES'];d=j['domain']
    check(d==e.G and os.environ.get('R19A_LEASE') and j['stage'] in ('placement','score'),'scope')
    check(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==u,'physical device')
    dev=next(x for x in read(R13/'checks/devices.json') if x['uuid']==u)
    e.sim(d).protocol()
    testing=j['stage']=='placement'
    engine=req.Engine(d) if testing else Engine(d)
    try:
        if testing:probe(d,dev,engine)
        else:
            req.migration(d,dev,engine,False)
            e.run(j,dev,engine)
    finally:engine.close()
if __name__=='__main__':main(json.loads(sys.argv[1]))
