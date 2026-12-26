"""Optional, immutable per-episode RGB for only the frames accessed by the frozen plan."""
from functools import lru_cache
from pathlib import Path
import hashlib
import os
import json
import numpy as np
import av
from domain_data import BASE, REV, VECTORS, raw_vectors

FRAME_BYTES=256*256*3
PLANS=BASE/'plans'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(4*1024*1024),b''):h.update(data)
    return h.hexdigest()


@lru_cache(1)
def layout():
    idx=json.loads((PLANS/'index.json').read_bytes())
    schedule=json.loads((PLANS/'schedule.json').read_bytes())
    assert idx['revision']==schedule['revision']==REV
    manifest=dict(revision=REV,format='rgb24-256-256+trailing-sha256-v1',pyav=av.__version__,
         libraries=av.library_versions,reader_sha256=sha(BASE/'src/domain_data.py'),
         index_sha256=sha(PLANS/'index.json'),schedule_sha256=sha(PLANS/'schedule.json'),
         windows_sha256=sha(PLANS/'windows.npy'))
    signature=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    folder=BASE/'cache/frames'/signature
    offsets=np.concatenate(([0],np.cumsum(idx['lengths'])))
    windows=np.load(PLANS/'windows.npy',mmap_mode='r',allow_pickle=False).reshape(-1)
    flat=offsets[windows['episode']]+windows['t']
    assert np.array_equal(flat+12<offsets[windows['episode']+1],windows['future'])
    wanted=np.zeros(offsets[-1],dtype=bool)
    wanted[flat]=True
    wanted[flat[windows['future']]+12]=True
    assert np.all(np.add.reduceat(wanted,offsets[:-1])>0)
    first=np.cumsum(wanted,dtype=np.int32)-wanted
    local=np.full(len(wanted),-1,dtype=np.int32)
    local[wanted]=(first-np.repeat(first[offsets[:-1]],np.diff(offsets)))[wanted]
    wanted.setflags(write=False)
    local.setflags(write=False)
    return folder,manifest,offsets,wanted,local


def episode_file(folder,i):
    return folder/f'{i//1000:02d}'/f'{i:05d}.rgb'


@lru_cache(1)
def vector_table():
    table=np.load(VECTORS,mmap_mode='r',allow_pickle=False)
    if table.shape != (6020058,2,29) or table.dtype!=np.float32:
        raise ValueError('invalid GR1 vectors')
    return table


def read_many(ds,items):
    """Preserve slot order, including duplicates. Every cache miss reads the same raw sample."""
    items=list(items)
    if not (PLANS/'schedule.json').exists():return [ds.read(e,t) for e,t in items]
    folder,_,offsets,wanted,slots=layout()
    out=[None]*len(items)
    by_ep={}
    for j,(e,t) in enumerate(items):
        e,t=int(e),int(t)
        if not 0<=e<len(ds.lengths) or not 0<=t<ds.lengths[e]:raise IndexError((e,t))
        by_ep.setdefault(e,[]).append((j,t))
    for e,indices in by_ep.items():
        path=episode_file(folder,e)
        if not path.is_file():
            for j,t in indices:out[j]=ds.read(e,t)
            continue
        start,end=offsets[e:e+2]
        length=int(end-start)
        n=int(wanted[start:end].sum())
        if VECTORS.is_file():vec=vector_table()[start:end]
        else:vec=raw_vectors(ds.paths(e)[0],e%1000,length,ds.text[e,1])[0].astype(np.float32)
        with path.open('rb',buffering=0) as f:
            fd=f.fileno()
            if os.fstat(fd).st_size!=n*(FRAME_BYTES+32):
                raise ValueError(f'cache length mismatch {path}')
            decoded={}
            def rgb(i):
                if i in decoded:return decoded[i]
                slot=int(slots[start+i])
                image=os.pread(fd,FRAME_BYTES,slot*FRAME_BYTES)
                ref=os.pread(fd,32,n*FRAME_BYTES+slot*32)
                if len(image)!=FRAME_BYTES or hashlib.sha256(image).digest()!=ref:
                    raise ValueError(f'RGB integrity failure {path} frame {i}')
                decoded[i]=np.frombuffer(image,dtype=np.uint8).reshape(256,256,3).copy()
                return decoded[i]
            for j,t in indices:
                if slots[start+t]<0 or (t+12<length and slots[start+t+12]<0):
                    out[j]=ds.read(e,t)
                else:
                    out[j]=dict(image=rgb(t),future=rgb(t+12) if t+12<length else None,
                        state=vec[t,0].copy(),action=np.ascontiguousarray(vec[np.minimum(t+np.arange(32),length-1),1]),
                        prompt_id=int(ds.text[e,0]))
    return out
