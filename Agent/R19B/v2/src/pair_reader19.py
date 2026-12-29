"""Prepare two consecutive GR1 raw packets in parallel, one ordered writer per packet."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from collections import Counter
import os
import signal
import time
import numpy as np
import rgb_reader19 as rgb
from base19 import B,CONTROL,write,read,sha,stamp,locked

d=rgb.d
partitions=rgb.decode19.GROUPS
cpu_threads=6
sub=None

def install_reader():
    reader=rgb.setup(True)
    rgb.domain_cache.read_many=reader.read_many
    return reader

def worker(k):
    global sub
    if sub is None:
        from domain_data import Dataset
        sub=(install_reader(),Dataset(),ThreadPoolExecutor(max_workers=cpu_threads))
    r,ds,pool=sub
    assert 0<=k<d.END
    d.pk.prepare(k,ds,pool,partitions)
    data=d.pk.readpacket(k)
    assert np.array_equal(d.pk.promptmap()[data['position']],data['prompt_id'])
    return k,r.stats(),r.signature,os.getpid()

def main():
    assert __debug__ and d.BENCH=='robocasa_gr1' and not os.getenv('CUDA_VISIBLE_DEVICES')
    stop=False
    def finish(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,finish)
    proof=read(rgb.decode19.proof)
    assert proof['status']=='PASS' and proof['identity']==rgb.decode19.identity()
    signature=sha(__file__)
    prepare=d.pk.prepare
    with locked(d.R/'decode.lock',False), ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context('spawn')) as extra:
        reader=install_reader()
        pending={}
        previous={}
        child=None
        count=0
        began=time.monotonic()
        def traced(k,ds,pool,threads):
            nonlocal previous,child,count
            if stop:raise SystemExit(0)
            if k not in pending and d.packet(k).exists():
                return prepare(k,ds,pool,threads)
            start=time.monotonic()
            if k in pending:
                result,previous,key,child=pending.pop(k).result(timeout=120)
                assert result==k and key==reader.signature and d.packet(k).exists()
            else:
                assert not pending
                if k!=d.PROBE and k+1<min(d.END,d.position()+48) and not d.packet(k+1).exists():
                    pending[k+1]=extra.submit(worker,k+1)
                prepare(k,ds,pool,partitions)
            count+=1
            write(d.R/'rgb_reuse.json',dict(signature=reader.signature,source=signature,time=stamp(),
                  index=k,packets=count,seconds=time.monotonic()-start,elapsed=time.monotonic()-began,
                  pid=os.getpid(),child=child,**(Counter(reader.stats())+Counter(previous))))
        d.pk.prepare=traced
        write(d.R/'reader.json',dict(pid=os.getpid(),since=stamp(),source=signature,
              thread_count=cpu_threads,instances=2,partitions=partitions,signature=reader.signature))
        d.decode()

if __name__=='__main__':
    try:main()
    except Exception as exc:
        write(CONTROL/'pair_reader_failed.json',dict(time=stamp(),pid=os.getpid(),error=repr(exc)))
        raise
