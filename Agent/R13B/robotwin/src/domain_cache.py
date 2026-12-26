"""RoboTwin RGB reader for fixed windows. Explicit `build` only. No implicit cache creation."""
from __future__ import annotations
import argparse,collections,ctypes,fcntl,hashlib,json,operator,os,shutil,subprocess,sys,tempfile,time
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import av,numpy as np,PIL
from PIL import Image
from domain_data import OUT,CAMS,Dataset,video_path,rgb,pack,EXEC,H
from twin_index import put,sha

S=(384,320,3)
SIZE=384*320*3
CPP=OUT/'src/twin_bilinear.cpp'
FLAGS=['-std=c++17','-O3','-fPIC','-shared','-march=icelake-server','-fno-fast-math']
def require(ok,msg):
    if not ok:raise ValueError(msg)
def hash_bytes(x):return hashlib.sha256(x).hexdigest()
def sign(d):return hash_bytes(json.dumps(d,sort_keys=True,separators=(',',':')).encode())
def supported():
    flags=set(next(x for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('flags')).split())
    return {'avx512f','avx512bw','avx512vbmi','avx512_vnni','avx512vl'}<=flags
@lru_cache(1)
def signature():
    g0=json.loads((OUT/'checks/g0_data.json').read_text())
    require(g0['passed'] and g0['locked']['src/domain_data.py']==sha(OUT/'src/domain_data.py'),'G0 source')
    files=['plans/schedule.json','checks/g0_data.json','src/domain_data.py','src/twin_bilinear.cpp','src/domain_cache.py']
    return sign(dict(version=1,files={k:sha(OUT/k) for k in files},PIL=PIL.__version__,av=av.__version__,numpy=np.__version__,flags=FLAGS))
@lru_cache(1)
def cache_dir():
    return OUT/'cache/frames'/signature()
def probe_file():return OUT/'checks'/('frame_simd_'+signature()+'.json')
def binary():return OUT/'cache/bilinear'/(signature()+'.so')
def function():
    fn=ctypes.CDLL(str(binary())).twin_bilinear
    fn.argtypes=(ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int)
    fn.restype=None
    return fn
@lru_cache(1)
def verified_fn():
    if not probe_file().exists() or not supported() or os.getenv('R13B_TWIN_SIMD','1')=='0':return None
    gate=json.loads(probe_file().read_text())
    require(gate['passed'] and gate['key']==signature() and gate['so_sha256']==sha(binary()),'SIMD signature')
    return function()

def resize_into(frame,dest,head,fn):
    require(frame.dtype==np.uint8 and frame.shape==(480,640,3),'raw RGB shape')
    require(dest.shape==((256,320,3) if head else (128,160,3)) and dest.dtype==np.uint8 and dest.strides[1:]==(3,1) and dest.strides[0]>=dest.shape[1]*3 and dest.flags.writeable,'output view')
    if fn is None:
        dest[:]=np.asarray(Image.fromarray(frame,mode='RGB').resize((dest.shape[1],dest.shape[0]),resample=Image.Resampling.BILINEAR))
    else:
        frame=np.ascontiguousarray(frame)
        fn(frame.ctypes.data,dest.ctypes.data,int(head),dest.strides[0])

def decode(e,want,n,fn):
    """Read sparse frame requests by exact seek, dense requests once per keyframe group."""
    slots={int(t):i for i,t in enumerate(want)}
    require(len(slots)==len(want) and min(slots)>=0 and max(slots)<n,'bad positions')
    out=np.empty((len(want),*S),np.uint8)
    regions=(out[:,:256],out[:,256:,:160],out[:,256:,160:])
    for j,cam in enumerate(CAMS):
        path=video_path(e,cam)
        def sparse():
            for t,raw in rgb(path,slots,n).items():resize_into(raw,regions[j][slots[t]],j==0,fn)
        if len(want)<=6:
            sparse()
            continue
        with av.open(str(path)) as c:
            stream=c.streams.video[0];stream.codec_context.thread_count=1
            require(stream.frames==n and stream.average_rate==50 and stream.time_base*12800==1 and stream.start_time==0,path)
            count=0;m=0
            for p in c.demux(stream):
                if not p.size:continue
                t=count;count+=1
                require(p.pts==256*t,(e,t,p.pts))
                if not t%2 and not p.is_keyframe:break
                if t not in slots and (t%2 or t+1 not in slots):continue
                frames=p.decode()
                if len(frames)!=1 or frames[0].pts!=256*t:break
                if t in slots:
                    resize_into(frames[0].to_ndarray(format='rgb24'),regions[j][slots[t]],j==0,fn)
                    m+=1
            else:
                require(count==n and m==len(want),(e,j,count,m))
                continue
        sparse()
    return out

def paths(e):
    p=cache_dir()/f'{e//500:02d}'/f'{e:06d}.bin'
    return p,p.with_suffix('.json')

def meta(e):
    data,idx=paths(e)
    row=json.loads(idx.read_text())
    digest=row.pop('digest')
    require(sign(row)==digest and row['key']==signature() and row['episode']==e and len(row['times'])==len(row['hashes']) and len(row['times'])*SIZE==data.stat().st_size,idx)
    return row

def load_frames(ds,e,times,fn):
    data,idx=paths(e)
    missing=set(times);out={}
    if idx.exists():
        m=meta(e)
        where={t:i for i,t in enumerate(m['times'])}
        with data.open('rb',buffering=0) as f:
            for t in sorted(missing.intersection(where)):
                k=where[t];f.seek(k*SIZE)
                raw=f.read(SIZE)
                require(len(raw)==SIZE and hash_bytes(raw)==m['hashes'][k],(e,t,'cached image checksum'))
                out[t]=np.frombuffer(raw,np.uint8).reshape(S)
                missing.remove(t)
    if missing:
        todo=sorted(missing)
        out.update(zip(todo,decode(e,todo,int(ds.lengths[e]),fn)))
    return out

def _read_many(ds,items,fn):
    items=[(operator.index(e),operator.index(t)) for e,t in items]
    groups=collections.defaultdict(set)
    for e,t in items:
        if not 0<=e<len(ds.lengths) or not 0<=t<int(ds.lengths[e]):raise IndexError((e,t))
        groups[e].add(t)
        if t+EXEC<ds.lengths[e]:groups[e].add(t+EXEC)
    images={e:load_frames(ds,e,need,fn) for e,need in groups.items()}
    rows=[]
    for e,t in items:
        start=int(ds.starts[e]);end=start+int(ds.lengths[e]);anchor=start+t
        rows.append(dict(image=images[e][t],future=images[e].get(t+EXEC),
                         state=ds.states[anchor].copy(),action=ds.actions[np.minimum(np.arange(H)+anchor,end-1)],
                         prompt_id=int(ds.prompt_id[anchor])))
    return rows

def read_many(ds,items):return _read_many(ds,items,verified_fn())

def planned(ds):
    sched=json.loads((OUT/'plans/schedule.json').read_text())
    for name,checksum in sched['sha256'].items():require(sha(OUT/'plans'/name)==checksum,name)
    rows=np.load(OUT/'plans/windows.npy',mmap_mode='r').reshape(-1)
    anchors=np.load(OUT/'plans/anchors.npy')
    require(np.array_equal(anchors,ds.starts[rows['episode']]+rows['t']),'anchors')
    require(np.array_equal(rows['future'],rows['t']+EXEC<ds.lengths[rows['episode']]),'future mask')
    wanted=np.zeros(len(ds),bool)
    wanted[anchors]=True;wanted[anchors[rows['future']]+EXEC]=True
    return rows,wanted

def times_for(ds,wanted,e):
    base=ds.starts[e]
    return np.flatnonzero(wanted[base:base+ds.lengths[e]]).tolist()

def compare_samples(a,b):
    require(len(a)==len(b),'batch length')
    for x,y in zip(a,b):
        require(set(x)==set(y),'fields')
        for name in x:
            if isinstance(x[name],np.ndarray):
                require(x[name].dtype==y[name].dtype and x[name].shape==y[name].shape and x[name].tobytes()==y[name].tobytes(),name)
            else:require(x[name]==y[name],name)

def probe(ds):
    require(supported(),'requires AVX512 VBMI and VNNI')
    if probe_file().exists():
        require(verified_fn() is not None,'SIMD unavailable')
        print('verified',probe_file())
        return
    binary().parent.mkdir(exist_ok=True,parents=True)
    tmp=binary().with_suffix('.part')
    subprocess.run(['g++',*FLAGS,str(CPP),'-o',str(tmp)],check=True)
    os.replace(tmp,binary());fn=function()
    rng=np.random.default_rng(420)
    test=np.empty(S,np.uint8)
    for i in range(67):
        a=rng.integers(0,256,(480,640,3),np.uint8)
        if i==0:a.fill(0)
        if i==1:a.fill(255)
        if i==2:a[::2]=0;a[1::2]=255
        for j,dst in enumerate((test[:256],test[256:,:160],test[256:,160:])):
            resize_into(a,dst,j==0,fn)
        require(np.array_equal(test,pack([a,a,a])),('random uint8',i))
    rows,wanted=planned(ds)
    old=json.loads((OUT/'checks/frame_probe.json').read_text()) if (OUT/'checks/frame_probe.json').exists() else None
    episodes=list(map(int,rows[:8]['episode']))
    positions=[times_for(ds,wanted,e) for e in episodes]
    nf=sum(map(len,positions))
    total=int(wanted.sum())
    h=hashlib.sha256()
    start=time.monotonic()
    with tempfile.TemporaryFile(dir=OUT/'tmp') as f:
        for e,times in zip(episodes,positions):
            frames=decode(e,times,int(ds.lengths[e]),fn)
            h.update(frames);f.write(memoryview(frames))
        f.flush();os.fdatasync(f.fileno())
    elapsed=time.monotonic()-start
    if old:
        require(old['episodes']==episodes and old['probe_frames']==nf and h.hexdigest()==old['reference_sha256'],'dense decode vs PIL')
    else:
        reference=hashlib.sha256()
        for e,times in zip(episodes,positions):reference.update(decode(e,times,int(ds.lengths[e]),None))
        require(h.hexdigest()==reference.hexdigest(),'dense decode vs PIL')
    stats=[];todo=[(int(r['episode']),int(r['t'])) for r in rows[:48]]+[(0,0),(0,0),(50,140)]
    for variant in (fn,None):
        tick=time.monotonic()
        if variant is not None:fast=_read_many(ds,todo,fn)
        else:reference=ds.read_many(todo)
        stats.append(time.monotonic()-tick)
    compare_samples(fast,reference)
    result=dict(key=signature(),passed=True,so_sha256=sha(binary()),random_patterns=67,unique_frames=total,total_bytes=total*SIZE,episodes=episodes,
                frames=nf,reference_sha256=h.hexdigest(),sequential_seconds=elapsed,frames_per_s=nf/elapsed,
                equivalent_windows_per_s=nf/elapsed*len(rows)/total,sparse_checks=len(todo),
                sparse_seconds=stats,online_windows_per_s=[len(todo)/t for t in stats])
    put(probe_file(),result);print(result,flush=True)

def create(ds,wanted,e,fn):
    times=times_for(ds,wanted,e)
    data,idx=paths(e)
    data.parent.mkdir(exist_ok=True,parents=True)
    if idx.exists():
        m=meta(e)
        require(m['times']==times,idx)
        with data.open('rb') as f:
            for expected in m['hashes']:require(hash_bytes(f.read(SIZE))==expected,data)
        return (len(times),0)
    require(shutil.disk_usage(OUT).free>=128*2**30+len(times)*SIZE,'disk reserve')
    temp=data.with_suffix('.part')
    frames=decode(e,times,int(ds.lengths[e]),fn)
    row=dict(key=signature(),episode=e,times=times,hashes=[hash_bytes(a) for a in frames])
    with temp.open('wb') as f:
        f.write(memoryview(frames));f.flush();os.fdatasync(f.fileno())
    os.replace(temp,data)
    put(idx,dict(row,digest=sign(row)))
    return (len(times),len(times))

def build(ds,nworkers,limit,first):
    rows,wanted=planned(ds)
    consumed=int(first)*128
    require(0<=consumed<len(rows),'first step')
    order=list(dict.fromkeys(map(int,rows[consumed:]['episode'])))
    if limit:order=order[:limit]
    fn=verified_fn()
    worker=lambda e:create(ds,wanted,e,fn)
    start=time.monotonic();prepared=0;new=0
    print('start',len(order),signature(),nworkers,'SIMD',fn is not None,flush=True)
    with ThreadPoolExecutor(max_workers=nworkers) as pool:
        # Bound in-flight episodes and temp storage. Each owner publishes its bytes before its checksums.
        for lo in range(0,len(order),nworkers):
            for n,written in pool.map(worker,order[lo:lo+nworkers]):
                prepared+=n;new+=written
            if lo%(32*nworkers)==0 or lo+nworkers>=len(order):
                status=dict(key=signature(),episodes=min(lo+nworkers,len(order)),requested=len(order),first=first,frames=prepared,new=new,
                            elapsed=time.monotonic()-start,frames_per_s=new/max(.001,time.monotonic()-start))
                put(cache_dir()/'progress.json',status);print(status,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['probe','build','inspect'])
    parser.add_argument('--threads',type=int,choices=(1,2,3,4),default=1)
    parser.add_argument('--limit',type=int,default=0,help='maximum episodes. 0 means all')
    parser.add_argument('--first',type=int,default=0,help='first training step, zero based')
    args=parser.parse_args()
    require(args.limit>=0,'--limit')
    ds=Dataset()
    if args.mode=='inspect':
        rows,wanted=planned(ds)
        print('windows',len(rows),'frames',int(wanted.sum()),'bytes',int(wanted.sum())*SIZE,'key',signature(),'SIMD',verified_fn() is not None)
        return
    with (OUT/'run/frame_cache.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=='probe':probe(ds)
        else:build(ds,args.threads,args.limit,args.first)
if __name__=='__main__':main()
