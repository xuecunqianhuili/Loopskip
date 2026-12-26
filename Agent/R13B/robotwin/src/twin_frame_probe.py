"""CPU throughput microbenchmark using planned R13B anchors, no cache installation."""
import hashlib,time,tempfile,os,json,sys,resource
import av
import numpy as np
from domain_data import Dataset,video_path,CAMS,OUT,pack
from PIL import Image
from twin_index import put

def epdecode(e,want,n):
    indices={t:i for i,t in enumerate(want)}
    out=np.empty((len(want),384,320,3),np.uint8)
    for j,k in enumerate(CAMS):
        m=0
        with av.open(str(video_path(e,k))) as c:
            s=c.streams.video[0]
            s.codec_context.thread_count=1
            if s.frames!=n or s.average_rate!=50 or s.time_base*12800!=1 or s.start_time!=0:raise ValueError(e)
            size=(320,256) if not j else (160,128)
            dest=(out[:,:256],out[:,256:,:160],out[:,256:,160:])[j]
            pcount=0
            for p in c.demux(s):
                if not p.size:continue
                t=pcount;pcount+=1
                if p.pts!=256*t:raise ValueError((e,t,p.pts))
                if not t%2:
                    if not p.is_keyframe:raise ValueError((e,t,p.pts))
                    if t not in indices and t+1 not in indices:continue
                if t%2 and t not in indices:continue
                frames=p.decode()
                if len(frames)!=1 or frames[0].pts!=256*t:raise ValueError((e,t,len(frames)))
                if t in indices:
                    raw=frames[0].to_ndarray(format='rgb24')
                    if raw.shape!=(480,640,3):raise ValueError(raw.shape)
                    dest[indices[t]]=np.asarray(Image.fromarray(raw,mode='RGB').resize(size,resample=Image.Resampling.BILINEAR))
                    m+=1
            assert pcount==n and m==len(want)
    return out

def main():
    a=np.load(OUT/'plans/windows.npy',mmap_mode='r').reshape(-1)
    b=np.load(OUT/'plans/anchors.npy')
    data=Dataset()
    assert np.array_equal(b,data.starts[a['episode']]+a['t'])
    mask=np.zeros(len(data),bool);mask[b]=True;mask[b[a['future']]+24]=True
    episodes=list(map(int,a[:8]['episode']))
    times=[np.flatnonzero(mask[data.starts[e]:data.starts[e]+data.lengths[e]]).tolist() for e in episodes]
    print('dataset',len(a),int(mask.sum()),'probe',episodes,[len(x) for x in times],flush=True)
    nf=sum(map(len,times))
    started=time.monotonic()
    with tempfile.TemporaryFile(dir=OUT/'tmp') as temp:
        temp.truncate(nf*384*320*3)
        mem=np.memmap(temp,mode='r+',dtype=np.uint8,shape=(nf,384,320,3))
        i=0;tot=0;write=0
        h=hashlib.sha256()
        for e,w in zip(episodes,times):
            tick=time.monotonic()
            frames=epdecode(e,w,int(data.lengths[e]))
            tot+=time.monotonic()-tick
            tick=time.monotonic()
            mem[i:i+len(w)]=frames
            h.update(frames)
            write+=time.monotonic()-tick
            i+=len(w)
            print('decoded',e,len(w),round(i/tot,2),'fps',flush=True)
        mem.flush();os.fdatasync(temp.fileno());del mem
        elapsed=time.monotonic()-started
        print('raw_fps',nf/tot,'mmap_fps',nf/elapsed,'elapsed',elapsed,flush=True)
        ref=hashlib.sha256();tick=time.monotonic()
        for e,w in zip(episodes,times):
            views=[__import__('domain_data').rgb(video_path(e,k),w,int(data.lengths[e])) for k in CAMS]
            for t in w:ref.update(pack([v[t] for v in views]))
            del views
        ref_s=time.monotonic()-tick
        assert h.hexdigest()==ref.hexdigest()
        result=dict(episodes=episodes,total_windows=len(a),unique_frames=int(mask.sum()),total_bytes=int(mask.sum())*384*320*3,probe_frames=nf,sha256=h.hexdigest(),reference_sha256=ref.hexdigest(),decode_s=tot,write_hash_s=write,flush_s=elapsed-tot-write,baseline_grouped_s=ref_s,end_to_end_s=elapsed,frames_per_s=nf/elapsed,equivalent_windows_per_s=nf/elapsed*len(a)/int(mask.sum()),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(result,flush=True)
        put(OUT/'checks/frame_probe.json',result)
if __name__=='__main__':main()
