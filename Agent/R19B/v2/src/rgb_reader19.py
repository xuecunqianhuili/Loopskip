"""Decode only GR1 training windows with verified sparse frame reuse."""
import os
import signal
import time
import decode19
import domain_cache
import raw_cache19
from base19 import read,write,sha,stamp

d=decode19.d

def setup(writable):
    record=read(d.C/'raw_cache19.json')
    assert record['adapter_sha256']==raw_cache19.ADAPTER_SHA and record['status']=='PASS'
    reader=raw_cache19.make_reader(writable=writable)
    assert record['batch']['signature']==reader.signature and record['batch']['raw_key']==d.rawkey()
    assert read(decode19.proof)['identity']==decode19.identity()
    return reader

def main():
    reader=setup(True)
    domain_cache.read_many=reader.read_many
    prepare=d.pk.prepare
    began=time.monotonic()
    count=0
    stop=False
    def finish(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,finish)
    def traced(k,*args):
        nonlocal count
        if stop:raise SystemExit(0)
        present=d.packet(k).exists()
        start=time.monotonic()
        prepare(k,*args)
        if not present:
            count+=1
            now=time.monotonic()
            write(d.R/'rgb_reuse.json',dict(signature=reader.signature,source=sha(__file__),
                    time=stamp(),index=k,packets=count,seconds=now-start,elapsed=now-began,
                    pid=os.getpid(),**reader.stats()))
    d.pk.prepare=traced
    decode19.run()

if __name__=='__main__':main()
