"""Finish the idle bridge and prepare the ledger for the resident dispatcher."""
from common22 import *
import jobs22
def transition():
    a=read('state/supervisor.json')
    check(a['pid']==1301158 and a['collection']==ident(),'ownership')
    while birth(a['pid'])==a['birth']:time.sleep(.5)
    while True:
        with lock('guardian') as idle:
            if idle:break
        time.sleep(.5)
    check(not get('state/jobs.json') and not any(Path('state/dispatch').glob('*.json')),'residual work')
    if Path('state/STOP').is_file():
        s=read('state/STOP')
        check(s.get('old')==a['pid'],'unrelated request')
        Path('state/STOP').unlink()
        put('state/idle_transition.json',s)
    put('state/jobs.json',get('state/prepared.json'))
    print('services carried forward',list(get('state/jobs.json')),flush=True)
if __name__=='__main__':
    transition()
    with lock('guardian') as guardian,lock('control') as controller:
        check(guardian and controller,'duplicate')
        import capacity22 as cap
        cap.restore()
        last=0
        def beat():
            global last
            if time.time()-last<8:return
            jobs=read('state/jobs.json')
            for i in range(8):cap.transaction([i],jobs,[],lambda a:2600)
            cap.persist();last=time.time()
        rows=jobs22.Ledger(pulse=beat)
        while not Path('state/equal_ready.json').exists():
            beat();time.sleep(.5)
        check(read('state/equal_ready.json')['collection']==ident(),'code scope')
        import control22
        control22.Supervisor(None,preloaded=rows).loop()
