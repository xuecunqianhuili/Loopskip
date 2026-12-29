"""GR1 ordered CPU work queues. Reuse the signed packet builder and original reader."""
import data19 as d
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import os
import sys
import time

GROUPS=32
WORKERS=10
proof=d.C/'ordered_reader.json'

def identity():
    return dict(domain=d.BENCH,reader=d.sha(d.pk.__file__),adapter=d.sha(__file__),
                key=d.rawkey(),groups=GROUPS,workers=WORKERS,signature=d.sha(d.SOURCE/'src/domain_cache.py'))

def verify():
    from domain_data import Dataset
    import domain_cache
    ds=Dataset()
    domain_cache.layout()
    k=d.position()
    known=d.pk.readpacket(k)
    win=d.pk.windows()[known['position']]
    todo=[(int(row['episode']),int(row['t'])) for row in win]
    part=d.GB//GROUPS
    began=time.monotonic()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        rows=[v for sub in pool.map(lambda a:domain_cache.read_many(ds,a),
              [todo[i:i+part] for i in range(0,d.GB,part)]) for v in sub]
    dt=time.monotonic()-began
    assert len(rows)==d.GB and np.array_equal([v['future'] is not None for v in rows],win['future'])
    for field in ('image','future','action','state','prompt_id'):
        new=np.stack([v[field] for v in rows if v[field] is not None])
        assert new.dtype==known[field].dtype and new.shape==known[field].shape
        assert new.tobytes()==known[field].tobytes(),field
    rec=dict(status='PASS',identity=identity(),packet=d.sha(d.pk.packet_file(k)),index=k,
             seconds=dt,samples_s=d.GB/dt,time=d.stamp(),count=d.GB,nfuture=len(known['future']))
    d.write(proof,rec)
    print(rec,flush=True)

def run():
    record=d.read(proof)
    assert record['status']=='PASS' and record['identity']==identity()
    original=d.pk.prepare
    def ordered(k,ds,pool,count):
        # Only change submission granularity. map returns in input order.
        return original(k,ds,pool,GROUPS)
    d.pk.prepare=ordered
    d.ThreadPoolExecutor=lambda max_workers:ThreadPoolExecutor(max_workers=WORKERS)
    with d.locked(d.R/'decode.lock',False):
        d.write(d.R/'reader.json',dict(pid=os.getpid(),since=d.stamp(),proof=d.sha(proof),**identity()))
        d.decode()

if __name__=='__main__':
    assert __debug__ and d.BENCH=='robocasa_gr1' and d.GB==128 and not os.getenv('CUDA_VISIBLE_DEVICES')
    if sys.argv[1:]==['check']:verify()
    elif not sys.argv[1:]:run()
    else:raise ValueError('unexpected arguments')
