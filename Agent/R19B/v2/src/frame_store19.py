"""Disposable per-frame VAE memoization. Only lossless float32 values can be stored."""
import os
import fcntl
import shutil
import struct
import hashlib
from collections import Counter
import numpy as np

SHAPE=(16,1,32,32)
GROUP=4
BYTES=32768
STRIDE=64+BYTES
SLOTS=131072


class Store:
    def __init__(self,path,key,windows,reserve=768*2**30):
        self.path=path/key
        self.prefix=bytes.fromhex(key)
        assert len(self.prefix)==32 and self.path.resolve()==self.path
        self.path.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.windows=windows
        self.reserve=reserve
        self.fds={}
        self.metrics=Counter()
        self.can_write=False

    def close(self):
        for fd in self.fds.values():os.close(fd)
        self.fds.clear()

    def begin(self):
        self.can_write=shutil.disk_usage(self.path).free>=self.reserve
        if not self.can_write:self.metrics['low_space']+=1

    def slot(self,i):
        assert 0<=i<self.windows
        bucket,off=divmod(int(i),SLOTS)
        if bucket not in self.fds:
            path=self.path/f'{bucket:04}.frames'
            flags=os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW
            if self.can_write:flags|=os.O_CREAT
            self.fds[bucket]=os.open(path,flags,0o600)
        return self.fds[bucket],off*STRIDE

    def checksum(self,i,pixels,buf):
        return hashlib.sha256(self.prefix+struct.pack('<Q',i)+pixels+buf).digest()

    def receive(self,i,pixels,rec):
        if not rec or rec[:64]==bytes(64):return
        if len(rec)!=STRIDE or rec[32:64]!=self.checksum(i,rec[:32],rec[64:]):
            self.metrics['invalid']+=1
            return
        if rec[:32]!=pixels:raise ValueError(f'RGB identity drift for frame {i}')
        return rec[64:]

    def get(self,i,pixels):
        try:
            fd,off=self.slot(i)
            # A torn write is never usable. A concurrent producer can at most cause a miss.
            part=self.receive(i,pixels,os.pread(fd,STRIDE,off))
            if part is not None:
                bits=np.frombuffer(part,dtype='<u2').astype('<u4')
                bits<<=16
                self.metrics['hits']+=1
                return bits.view('<f4').reshape(SHAPE)
        except OSError:self.metrics['io_miss']+=1
        return None

    def put(self,i,pixels,z):
        if not self.can_write:return
        assert z.shape==SHAPE and z.dtype==np.float32 and len(pixels)==32
        u=z.view('<u4')
        # Store the high 16 bits only if *every* low bit is zero. No rounding.
        if (u&65535).any():
            self.metrics['unpacked']+=1
            return
        buf=(u>>16).astype('<u2').tobytes()
        try:
            fd,off=self.slot(i)
            fcntl.flock(fd,fcntl.LOCK_EX)
            try:
                prior=self.receive(i,pixels,os.pread(fd,STRIDE,off))
                if prior is not None:
                    if buf!=prior:raise ValueError(f'inconsistent latent for frame {i}')
                    return
                if os.pwrite(fd,buf,off+64)!=BYTES:raise OSError('short frame payload')
                head=pixels+self.checksum(i,pixels,buf)
                if os.pwrite(fd,head,off)!=64:raise OSError('short frame seal')
                self.metrics['writes']+=1
            finally:fcntl.flock(fd,fcntl.LOCK_UN)
        except OSError:self.metrics['write_errors']+=1


def assemble(native,pixels,ids,store):
    """Keep original B=4 groups for a cold batch and always preserve the original tail."""
    n=len(pixels)
    assert n==len(ids)>0 and pixels.dtype==np.uint8 and pixels.shape[1:]==(256,256,3)
    full=n//GROUP*GROUP
    hashes=[hashlib.sha256(memoryview(x)).digest() for x in pixels[:full]]
    missing=[]
    result=np.empty((n,*SHAPE),dtype=np.float32)
    for k in range(full):
        z=store.get(int(ids[k]),hashes[k])
        if z is None:missing.append(k)
        else:result[k]=z
    # B=4 is invariant. A final incomplete set of misses is evaluated in
    # its original groups, with already cached neighbors checked for equality.
    chunks=len(missing)//GROUP*GROUP
    groups=sorted({i//GROUP for i in missing[chunks:]})
    repeat=[i for g in groups for i in range(g*GROUP,g*GROUP+GROUP)]
    order=missing[:chunks]+repeat+list(range(full,n))
    if order:
        arg=pixels if order==list(range(n)) else pixels[order]
        computed=native(arg)
        assert computed.shape==(len(order),*SHAPE) and computed.dtype==np.float32
        pending=set(missing)
        for out,i in enumerate(order):
            if i<full and i not in pending:
                if computed[out].tobytes()!=result[i].tobytes():raise ValueError('latent replay differs')
            else:
                pending.discard(i)
                result[i]=computed[out]
        assert not pending
        for i in missing:store.put(int(ids[i]),hashes[i],result[i])
    store.metrics.update(requested=n,encoded=len(order),tail=n-full,full=full,groups=len(order)//GROUP)
    return result
