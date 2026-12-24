"""One case lock. Every stage gets fresh resident and simulator processes."""
from fleet import *
from publish14 import gate,publish

def start(case):
    lock=open(D/f'runtime/{case}.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(CHECK/'step0.json')['status']=='PASS'
    m=make(case)
    assert read(PL/'frozen.json')['signatures'][case]==m['signature_sha256']
    atomic(RES/case/'spec.json',m)
    if case in ARCHIVE and not (CHECK/f'invalidate_{case}.json').exists():
        assert case in ('F36','L30')
        group(m,'replay',REPEATS)
        return
    group(m,'repeatA',REPEATS)
    group(m,'repeatB',REPEATS)
    gate(m)
    group(m,'formal',range(500))
    publish(m)

if __name__=='__main__':start(sys.argv[1])
