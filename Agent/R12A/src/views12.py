"""Decode v3 AV1 video in presentation order. Only o_t of a complete H8 window is materialized."""
from base12 import *
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import av, numpy as np, torch, torchvision
from torchvision.transforms.functional import resize
from adapter.eval_libero import format_views
DIR=OUT/'cache/views'
def prepare(j):
    ident,(path,parts)=j
    st=time.monotonic()
    meta=DIR/f'{ident}.json'
    frames=DIR/f'{ident}.f32'
    total=parts[-1][2]
    targets={a+t for _,a,b in parts for t in samples(b-a)}
    probes={a+t for _,a,b in parts for t in [0,8*((b-a)//8//2),8*((b-a)//8-1)]}
    assert len(probes)==3*len(parts) and probes<=targets
    src=digest(path)
    conf=sig([ident,src,parts,'PyAV rgb24 -> R11 format_views',av.__version__,torch.__version__,torchvision.__version__,digest(R11/'src/adapter/eval_libero.py')])
    if meta.exists():
        m=read(meta)
        assert m['signature']==conf and m['sha256']==digest(frames)
        return m
    tmp=scratch(frames)
    h=hashlib.sha256()
    n=0
    first=0
    refs={}
    with av.open(str(path)) as container,tmp.open('wb',buffering=4<<20) as f:
        s=container.streams.video[0];s.thread_count=2
        assert (s.width,s.height,s.average_rate,s.frames)==(512,512,20,total)
        for idx,fr in enumerate(container.decode(s)):
            if fr.pts*fr.time_base*20!=idx:raise ValueError((ident,idx,fr.pts,fr.time_base))
            if idx not in targets:continue
            rgb=fr.to_ndarray(format='rgb24')
            x=resize(torch.from_numpy(rgb).permute(2,0,1).float()/255.,[224,224],antialias=True)
            x=(x*2.-1.).contiguous()
            if idx in probes:
                y=format_views([rgb])
                assert torch.equal(x,y) and x.dtype==torch.float32 and x.abs().max()<=1.000002,(ident,idx,(x-y).abs().max(),x.abs().max())
                if x.abs().max()>1 and not n%17:log("logs/resize_roundoff.jsonl",dict(video=ident,frame=idx,max_abs=x.abs().max().item(),bitwise=True))
                refs[idx]=[n,sha(rgb.tobytes()),sha(y.numpy().tobytes())]
            if n==0:first=time.monotonic()-st
            b=x.numpy().tobytes()
            f.write(b);h.update(b);n+=1
            if n%512==0:
                log('logs/decode.jsonl',dict(video=ident,windows=n,total=len(targets),elapsed=time.monotonic()-st))
                if float(Path('/proc/pressure/io').read_text().split()[1].split('=')[1])>5:time.sleep(1)
    assert idx+1==total and n==len(targets)
    checksum=finish(tmp,frames,h.hexdigest())
    m=dict(signature=conf,id=ident,path=str(path),source_sha256=src,frames=total,windows=n,sha256=checksum,probes=refs,first_s=first,elapsed=time.monotonic()-st)
    save(meta,m)
    print(ident,total,n,m['elapsed'],flush=True)
    return m
def jobs():
    work={}
    for suite in SUITES:
        for e in raw_eps(suite):
            for v in range(2):
                name,p,a,b=framepos(suite,e,v)
                parts=work.setdefault(name,(p,[]))[1]
                assert a==(parts[-1][-1] if parts else 0)
                parts.append([e['episode_index'],a,b])
    return sorted(work.items(),key=lambda it:-it[1][1][-1][2])
def run():
    with lock('runtime/views.lock'),ThreadPoolExecutor(4) as pool:
        results=list(pool.map(prepare,jobs()))
        save(DIR/'ready.json',{m['id']:digest(DIR/(m['id']+'.json')) for m in results})
if __name__=='__main__':run()
