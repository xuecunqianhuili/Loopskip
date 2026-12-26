"""Byte checks for planned samples, duplicate requests and genuine raw fallbacks."""
import numpy as np
import fcntl
from gr1_common import BASE, REV, dump, log, time, os, hashlib
from domain_data import Dataset
from domain_cache import layout,episode_file,read_many,sha

def main():
    lock=(BASE/'run/cache_test.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ds=Dataset()
    w=np.load(BASE/'plans/windows.npy',mmap_mode='r',allow_pickle=False).reshape(-1)
    order=np.argsort(w['episode'],kind='stable')
    split=np.searchsorted(w['episode'][order],np.arange(len(ds.lengths)+1))
    folder,info,offsets,take,slots=layout()
    samples=[]
    rows=[]
    misses=0
    digest=hashlib.sha256()
    for i in [k*1000+e for e in (0,500,999) for k in range(24)]:
        while not episode_file(folder,i).is_file():time.sleep(2)
        t=w['t'][order[split[i]:split[i+1]]]
        pair=[(i,int(t.min())),(i,int(t.max()))]
        unplanned=np.flatnonzero(~take[offsets[i]:offsets[i+1]])
        if i%1000==0 and len(unplanned):
            pair.append((i,int(unplanned[0])))
            misses+=1
        queries=[*pair,pair[0]]
        cached=read_many(ds,queries)
        actual=[ds.read(*sample) for sample in pair]
        for q,a,b in zip(queries,cached,[*actual,actual[0]]):
            assert a.keys()==b.keys() and a['prompt_id']==b['prompt_id'],q
            for key in ['image','future','state','action']:
                if b[key] is None:assert a[key] is None
                else:
                    assert a[key].dtype==b[key].dtype and a[key].shape==b[key].shape and a[key].tobytes()==b[key].tobytes(),(q,key)
                    digest.update(a[key].tobytes())
            samples.append(q)
        if len(samples)%24==0:log('checked',len(samples))
    dump(BASE/'checks/framecache_samples.json',dict(passed=True,revision=REV,signature=folder.name,queries=len(samples),
        raw_fallbacks=misses,cached_queries=len(samples)-misses,byte_sha256=digest.hexdigest(),
        samples=samples,reader_sha256=sha(BASE/'src/domain_cache.py')))
    log('PASS',len(samples),misses)

if __name__=='__main__':main()
