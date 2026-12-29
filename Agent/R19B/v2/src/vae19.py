"""Replay the frozen VAE only in the standalone GR1 producers. No training hooks."""
import os
import sys
import time
import train19 as tr
from base19 import CONTROL, sha, write, stamp

torch=tr.torch
role=sys.argv[1] if len(sys.argv)==2 else ''
source=sha(__file__)


class FrameGraph:
    def __init__(self):
        self.original=tr.f.encode
        self.model=None
        self.batches=0
        self.groups=0
        self.tails=0

    def forward(self):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=self.model.model.encode(self.static[:,:,None],self.model.scale)
            self.model.model.clear_cache()
        return y.float()

    def capture(self,v,chunk,dev):
        assert tr.f.BENC==4 and not tr.f.TWIN and not v.training
        assert all(not p.requires_grad for p in v.parameters())
        assert tuple(chunk.shape)==(4,3,256,256) and chunk.dtype==torch.bfloat16
        self.model=v
        self.static=chunk.clone()
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):self.forward()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph,stream=stream):
            self.output=self.forward()

    @torch.no_grad()
    def encode(self,v,pixels,dev):
        assert pixels.shape[1:]==(256,256,3) and len(pixels)>0
        n=len(pixels)//4*4
        if n==0:return self.original(v,pixels,dev)
        # R13 normalizes on the CPU. Keep its arithmetic and 4-frame grouping.
        x=torch.from_numpy(pixels[:n]).permute(0,3,1,2)
        src=(x.float()/255*2-1).to(torch.bfloat16).contiguous().pin_memory()
        batch=src.to(dev,non_blocking=True)
        if self.model is None:self.capture(v,batch[:4],dev)
        assert self.model is v
        parts=[]
        for group in batch.split(4):
            self.static.copy_(group)
            self.graph.replay()
            parts.append(self.output.clone())
            self.groups+=1
        if n<len(pixels):
            parts.append(self.original(v,pixels[n:],dev))
            self.tails+=1
        z=torch.cat(parts)
        assert len(z)==len(pixels) and torch.isfinite(z).all()
        self.batches+=1
        return z


def main():
    assert __debug__ and role in ('fill','ahead') and tr.BENCH=='robocasa_gr1'
    assert os.environ['R19B_DEVICE_POLICY']=='memory_shared_v1'
    reference=tr.encode_test
    job=os.environ['R19_JOB']
    graph=FrameGraph()
    def gate(dev,v):
        begin=time.monotonic()
        try:
            tr.f.encode=graph.encode
            result=reference(dev,v)
            assert result['identical'] and graph.groups>=32 and graph.batches==2
            rec=dict(source=source,job=job,role=role,groups=graph.groups,tails=graph.tails,
                     seconds=time.monotonic()-begin,time=stamp(),probe=result,**tr.e.gpu_meta())
            write(tr.C/('frame_graph-'+job+'.json'),dict(rec,status='PASS'),True)
            print('Frozen VAE replay gate',rec,flush=True)
            return result
        except Exception as exc:
            write(CONTROL/'vae_graph_failed.json',dict(time=stamp(),source=source,job=job,reason=repr(exc)))
            raise
    tr.encode_test=gate
    if role=='fill':
        import fill19
        fill19.run()
    else:tr.main()


if __name__=='__main__':main()
