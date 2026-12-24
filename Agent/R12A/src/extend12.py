"""Add a low-priority worker to the same locked queue under the measured memory budget."""
from base12 import *
from resources12 import inventory
from protocol12 import state11
import sys
def run(i):
    mgr=read('runtime/manager.lock')
    assert Path(f'/proc/{mgr}/cwd').resolve()==OUT
    state=read('STATUS.json')
    assert state['stage']=='GENERATING' and state11()['routes']==state['routes']
    need=read('checks/probe.json')['observed_MiB']+512
    snap=inventory(need)
    dev=next(x for x in snap if x['i']==i)
    assert min(x['free'] for x in snap if x['i']!=i)<10622
    if dev['b1'] or not 10622+need<=dev['free']<12288+need:return 75
    os.environ.update(CUDA_VISIBLE_DEVICES=dev['uuid'],R12A_SHARED_UUID=dev['uuid'],R12A_MANAGER_PID=str(mgr))
    import worker12
    pid=os.getpid()
    log('logs/processes.jsonl',dict(event='start',pid=pid,gpu=i,uuid=dev['uuid'],manager=mgr,cmd=sys.argv,log=f'logs/extra-{i}.log',reserve=10622,need=need))
    status(**{f'shared_gpu_{i}':dict(pid=pid,gpu=i,uuid=dev['uuid'],reserve_MiB=10622)})
    try:
        code=worker12.main(state['current_version'],state['routes'],i,'generate')
        log('logs/processes.jsonl',dict(event='exit',pid=pid,gpu=i,code=code))
        return code
    finally:
        status(**{f'shared_gpu_{i}':None})
if __name__=='__main__':raise SystemExit(run(int(sys.argv[1])))
