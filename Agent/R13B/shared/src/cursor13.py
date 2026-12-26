"""Recover a text cursor if a worker left after a committed shard but before its progress update."""
from common13 import *
import math
def resolve():
    import importlib.metadata
    relative=sig(dict(plan=sha(P/'text.json'),source=sha(S/'text13.py'),torch=importlib.metadata.version('torch'),chunk=16))
    return D/'cache/text'/relative
def sync():
    with locked(R/'text.lock'):
        d=resolve(); prior=maybe(R/'text.json',{})
        total=math.ceil(read(P/'text.json')['size']/128)
        n=0
        while n<total:
            path=d/f'{n:06}.pt';ok=path.with_suffix('.ok')
            if not ok.exists():break
            seal=read(ok)
            require(path.stat().st_size==seal['nbytes'] and (n<prior.get('written',0) or sha(path)==seal['sha256']),path)
            n+=1
        require(n>=prior.get('written',0),'unexpected text signature or missing signed shard')
        if n!=prior.get('written',0):
            write(R/'text.json',dict(prior,written=n,total=total,recovered=stamp(),signature=d.name))
        return n
if __name__=='__main__':print(resolve(),sync())
