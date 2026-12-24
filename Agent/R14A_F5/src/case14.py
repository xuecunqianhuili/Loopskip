from fleet import *

def start(case):
    assert read(CHECK/'step0.json')['status']=='PASS'
    check_replay()
    m=make(case)
    atomic(RES/case/'spec.json',m)
    group(m,'repeatA',REPEATS[:4])
    group(m,'repeatA',REPEATS)
    group(m,'repeatB',REPEATS)
    return m
if __name__=='__main__':
    lock=open(D/'runtime/run.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    m=start(sys.argv[1])
    import publish14
    publish14.gate(m)
    group(m,'formal',range(500))
    publish14.publish(m)
