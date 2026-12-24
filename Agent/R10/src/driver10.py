"""Dedicated lock and launcher for the restart tests and the single production trajectory."""
from launch10 import *
from seal10 import check
def step(label,**record):
    x=dict(stage=label,utc=now(),driver=os.getpid(),**record)
    save(LOG/'stage.json',x);log('stages.jsonl',x)
    print(now(),label,flush=True)
def execute():
    cfg=check()
    size=cfg['micro']
    if not (C/'G3.json').exists():
        sandbox=C/f'restart_{time.time_ns()}'
        for mode in ['continuous','half','interrupt','reload','verify']:
            label='G3_'+mode
            while True:
                step(label)
                if mode in ('interrupt','verify'):
                    code=invoke([sys.executable,'src/restart10.py',mode,str(sandbox)],os.environ.copy(),label,fd)
                else:code=ddp(size,'train10.py',[mode,str(sandbox)],label,fd)
                if code==75:
                    step('WAIT_'+label,reason='transient capacity',required_MiB=minimum(size))
                    time.sleep(75)
                    if mode in ('continuous','half','reload'):return False
                    continue
                if code:raise RuntimeError(f'{label} rc {code}')
                break
    check()
    assert read(C/'G3.json')['status']=='PASS'
    while not (C/'train.json').exists():
        assert digest(BASE)==BASE_SHA
        step('TRAIN')
        code=ddp(size,'train10.py',['formal',str(OUT)],'TRAIN',fd)
        if code==75:
            step('WAIT_TRAIN',reason='transient capacity',required_MiB=minimum(size))
            time.sleep(75);continue
        if code:raise RuntimeError(f'TRAIN rc {code}')
    assert read(C/'train.json')['step']==13020
    step('TRAIN_DONE')
    return True
if __name__=='__main__':
    with (RUN/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fd=lock.fileno()
        try:
            while not execute():pass
        except Exception as e:
            step('BLOCKED',reason=repr(e));raise
