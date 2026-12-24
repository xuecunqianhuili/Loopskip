"""Start or rearm the isolated supervisor after a signed preparation."""
from monitor09 import *
from lock09 import check
if __name__=='__main__':
    cfg=check()
    assert read(OUT/'run.lock')==ID
    controller=OUT/'src/control09.py'
    active=RUN/'execution.lock'
    with active.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old=get(RUN/'ready.json')
        if old:
            save(LOG/f'ready_{time.time_ns()}.json',old)
        save(RUN/'ready.json',dict(identity=ID,controller=digest(controller),activated=now(),signature=cfg['code_signature']))
