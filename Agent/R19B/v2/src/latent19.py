"""Signed reuse of full-size, deterministic GR1 frame encodings in VAE workers only."""
from collections import Counter
import hashlib
import os
import sys
import time
import numpy as np
import train19 as t
from base19 import B,CONTROL,read,write,sha,sig,stamp,locked
from frame_store19 import Store,assemble

torch=t.torch
job=os.environ.get('R19_JOB','')
role=sys.argv[1] if len(sys.argv)==2 else ''

def digest(arr):
    return hashlib.sha256(memoryview(np.ascontiguousarray(arr))).hexdigest()

def identity(dev,v):
    assert t.f.BENC==4 and not t.f.TWIN and not v.training and not any(p.requires_grad for p in v.parameters())
    assert torch.are_deterministic_algorithms_enabled()
    wan=t.e.WAN/'Wan2.1_VAE.pth'
    version=sha(wan)
    assert version==(t.e.A/'review/wan.sha256').read_text().split()[0]
    return dict(type='single_frame_v1',domain=t.BENCH,batch=4,wan=version,frame=t.f.key(),
                revision=t.CFG['revision'],index=t.CFG['index'],scale=t.hashstate(v.scale),
                torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                sm=list(torch.cuda.get_device_capability(dev)),source=sha(__file__),
                store=sha(B/'src/frame_store19.py'),encoder=sha(sys.modules[type(v.model).__module__].__file__),
                arithmetic='BF16 autocast to FP32, original B4, native final group')

class Memory:
    """An isolated probe. Synthetic hits come solely from this process's native result."""
    def __init__(self,values):
        self.z=values
        self.metrics=Counter()
    def get(self,i,h):
        if i%3==0:
            self.metrics['hits']+=1
            return self.z[i]
    def put(self,i,h,z):assert z.tobytes()==self.z[i].tobytes()


def install():
    old_gate=t.encode_test
    native=t.f.encode
    vision=t.f.vision
    def verify(dev,v):
        identity_data=identity(dev,v)
        key=sig(identity_data)
        proof=[]
        z=[]
        def capture(model,pixels,device):
            value=native(model,pixels,device)
            z.append(value.cpu().numpy())
            return value
        try:
            t.f.encode=capture
            probe=old_gate(dev,v)
            assert len(z)==2 and probe['identical']
            def verify_mix(model,pixels,device):
                ref=z[len(proof)]
                assert ref.dtype==np.float32 and len(ref)==len(pixels)
                n=len(pixels)//4*4
                assert n>=16
                # Change all four within-group positions and group membership.
                order=np.roll(np.arange(n),1)
                alt=native(model,pixels[order],device).cpu().numpy()
                assert alt.tobytes()==ref[order].tobytes()
                def first(a):return native(model,a,device).cpu().numpy()
                fixture=Memory(ref)
                result=assemble(first,pixels,np.arange(len(pixels)),fixture)
                assert result.tobytes()==ref.tobytes() and fixture.metrics['hits']>0
                proof.append(dict(rgb=digest(pixels),latent=digest(ref),permutation=digest(alt),
                                  mixed=digest(result),counts=dict(fixture.metrics)))
                return torch.from_numpy(result).to(dev)
            t.f.encode=verify_mix
            assert old_gate(dev,v)==probe and len(proof)==2
        finally:t.f.encode=native
        # Only a worker that matches the original check AND the first worker's
        # entire current and future tensors can read this cache namespace.
        with locked(t.R/'latent_gate.lock'):
            common=t.C/f'latent_probe_{key}.json'
            write(common,dict(identity=identity_data,probe=probe,full=proof,status='PASS'),True)
        store=Store(t.D/'cache'/'frame_latents',key,t.CFG['windows'])
        write(t.C/('latent-'+job+'.json'),dict(status='PASS',signature=key,time=stamp(),
              reference=sha(common),role=role,job=job,**t.e.gpu_meta()),True)
        offsets=np.cumsum([0]+read(t.P/'index.json')['lengths'],dtype=np.int64)
        assert len(offsets)==24001 and offsets[-1]==t.CFG['windows']
        count=0
        start=time.monotonic()
        def reuse(model,device,k,data=None,again=False):
            nonlocal count
            assert model is v and device==dev and again and data is not None
            assert np.array_equal(data['position'],t.pk.packet_positions(k))
            windows=t.pk.windows()[data['position']]
            ids=offsets[windows['episode']]+windows['t']
            future=ids[windows['future']]+12
            assert (future<offsets[windows['episode'][windows['future']]+1]).all()
            requests=[(data['image'],ids),(data['future'],future)]
            def cached(m,pixels,d):
                source,positions=requests.pop(0)
                assert source is pixels and v is m and d==dev
                def run(input_array):return native(m,input_array,d).cpu().numpy()
                result=assemble(run,pixels,positions,store)
                return torch.from_numpy(result).pin_memory().to(d,non_blocking=True)
            store.begin()
            try:
                t.f.encode=cached
                payload=vision(model,device,k,data,again=True)
                assert not requests
            finally:t.f.encode=native
            count+=1
            write(t.R/f'latent_{role}.json',dict(signature=key,pid=os.getpid(),job=job,time=stamp(),
                  k=k,packets=count,elapsed=time.monotonic()-start,stats=dict(store.metrics)))
            return payload
        t.f.vision=reuse
        print('Single-frame reuse verified',key,stamp(),flush=True)
        return probe
    t.encode_test=verify

def main():
    assert __debug__ and role in ('ahead','fill') and t.BENCH=='robocasa_gr1'
    assert job and os.environ['R19B_DEVICE_POLICY']=='memory_shared_v1'
    try:
        install()
        if role=='fill':
            import fill19
            fill19.run()
        else:t.main()
    except Exception as exc:
        write(CONTROL/'latent_failed.json',dict(time=stamp(),job=job,role=role,error=repr(exc)))
        raise

if __name__=='__main__':main()
