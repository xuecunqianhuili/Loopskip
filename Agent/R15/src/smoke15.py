"""One isolated end-to-end run starting at the two real label fixtures."""
from pathlib import Path
import os,time,sys,subprocess as sp,multiprocessing as mp,json
from common import read,digest,save
def smoke():
    from evalproto import checked,make,target
    root=Path('run/smoke')
    for action in ['train','select']:
        sp.run([sys.executable,'src/train.py',action,'--smoke','--device','cpu'],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    assert read(root/'checks/restart.json')['status']=='PASS'
    assert read(root/'results/offline.json')['dev_clean_reload_equal']
    meta=make('smoke')
    if not target('smoke',0).exists():
        a,b=mp.Pipe()
        attempt=str(time.time_ns())
        (Path('logs/R15/smoke')/attempt).mkdir(parents=True)
        p=sp.Popen([sys.executable,'src/eval15.py','smoke',attempt,str(os.getpid()),str(b.fileno())],pass_fds=[b.fileno()])
        b.close()
        try:
            assert a.poll(1100) and a.recv()==-2
            a.send(0)
            assert a.poll(1400) and a.recv()==0
            a.send(-1)
            assert p.wait(180)==0
        finally:
            a.close()
            if p.poll() is None:p.terminate();p.wait(60)
            if p.returncode in (74,75,-9):sys.exit(p.returncode)
    result=checked('smoke',0)
    assert result['execution']['signature']==meta and len(result['rows'])==4
    save(root/'checks/chain.json',dict(status='PASS',spec=meta,wave=digest(target('smoke',0)),requests=sum(r['requests'] for r in result['rows']),release=digest('plans/smoke.release')))
    test=sp.run([sys.executable,'src/latency15.py','--smoke'])
    save(root/'checks/timing_exit.json',dict(rc=test.returncode))
    print('real smoke PASS',flush=True)
if __name__=='__main__':smoke()
