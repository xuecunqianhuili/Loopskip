"""Build the plan's unique RGB frames. No latents, resampling or color conversions beyond official rgb24."""
import av
import fcntl
import numpy as np
import shutil
from domain_data import Dataset
from domain_cache import layout, episode_file, FRAME_BYTES, sha
from gr1_common import BASE, REV, dump, log, time, os, json, hashlib, ThreadPoolExecutor
from gr1_priority import priority


def main():
    lock=(BASE/'run/framecache.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    folder,manifest,offsets,wanted,slots=layout()
    folder.mkdir(parents=True,exist_ok=True)
    for k in range(24):(folder/f'{k:02d}').mkdir(exist_ok=True)
    dump(folder/'manifest.json',manifest)
    ds=Dataset()
    order,phases=priority()
    total=int(wanted.sum())
    workers=min(4,max(1,int(os.getenv('GR1_FRAME_WORKERS','2'))))
    threads=2
    def available(e):
        return all(x.exists() for x in ds.paths(e))
    def encode(e):
        out=episode_file(folder,e)
        start,end=offsets[e:e+2]
        take=wanted[start:end]
        n=int(take.sum())
        if out.exists():
            with out.open('rb') as f:
                digest=b''.join(hashlib.sha256(f.read(FRAME_BYTES)).digest() for _ in range(n))
                if f.tell()!=n*FRAME_BYTES or digest!=f.read():
                    raise ValueError(f'bad persisted RGB {out}')
            return e,n,hashlib.sha256(digest).hexdigest(),True
        video=ds.paths(e)[1]
        temp=out.with_suffix('.partial')
        hashes=[]
        with temp.open('wb') as writer,av.open(str(video)) as container:
            stream=container.streams.video[0]
            stream.thread_type='AUTO'
            stream.codec_context.thread_count=threads
            decoded=0
            for i,frame in enumerate(container.decode(stream)):
                if frame.pts*frame.time_base*20!=i:raise ValueError((e,i,'presentation order'))
                decoded+=1
                if not take[i]:continue
                assert slots[start+i]==len(hashes)
                rgb=np.ascontiguousarray(frame.to_ndarray(format='rgb24'))
                assert rgb.shape==(256,256,3) and rgb.dtype==np.uint8
                hashes.append(hashlib.sha256(rgb).digest())
                writer.write(rgb)
            assert decoded==end-start and len(hashes)==n
            digest=b''.join(hashes)
            writer.write(digest)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temp,out)
        return e,n,hashlib.sha256(digest).hexdigest(),False
    records={}
    begin=last=time.monotonic()
    frames=existing=0
    def status():
        info=dict(pid=os.getpid(),ts=time.time(),signature=folder.name,workers=workers,
            episodes=len(records),frames=frames,verified_existing=existing,total_frames=total,
            elapsed_s=time.monotonic()-begin,frames_per_s=(frames-existing)/max(time.monotonic()-begin,1),
            bytes=frames*(FRAME_BYTES+32),total_bytes=total*(FRAME_BYTES+32),
            phases={key:sum(i in records for i in order[:n]) for key,n in phases.items()})
        dump(BASE/'run/framecache.json',info);log(info)
    log('start',os.getpid(),workers,threads,total)
    with ThreadPoolExecutor(workers) as pool:
        pending=order[:]
        while pending:
            if shutil.disk_usage(BASE).free<512*1024**3:
                raise OSError('remaining disk below 512 GiB')
            group=[i for i in pending[:128] if available(i)][:workers*6]
            if group:
                for i,n,h,verified in pool.map(encode,group):
                    records[i]=(n,h)
                    frames+=n
                    if verified:existing+=n
                pending=[i for i in pending if i not in records]
            else:
                if (BASE/'checks/corpus_sha.json').exists():
                    raise FileNotFoundError(ds.paths(pending[0]))
                time.sleep(3)
            if time.monotonic()-last>=20:status();last=time.monotonic()
    assert len(records)==24000 and frames==total
    dump(folder/'sha256.json',records)
    dump(BASE/'checks/framecache.json',dict(passed=True,revision=REV,signature=folder.name,
          total_unique_rgb=frames,episodes=len(records),root_sha256=sha(folder/'sha256.json'),
          reader_sha256=sha(BASE/'src/domain_cache.py')))
    status()
    log('PASS',folder)
if __name__=='__main__':main()
