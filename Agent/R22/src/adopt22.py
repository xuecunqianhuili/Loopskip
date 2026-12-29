"""Cooperative R22-only scheduler changeover. No worker or controller signals."""
from common22 import *
import control22 as ctl
import jobs22

def adopt(source):
    record=read('state/supervisor.json')
    check(source==record['pid'] and ctl.alive(record) and record['collection']==ident(),'controller identity')
    s=read('STATUS.json')
    check(s.get('shared_dispatch') and s['stage']=='collect' and not s['formal'],'cooperative scheduler required')
    phase_check()
    data=jobs22.Ledger()
    check(data.stage()[0]=='collect','phase transition')
    check(record==read('state/supervisor.json') and ctl.alive(record),'changed before handoff')
    ticket=dict(source=[source,record['birth']],target=[os.getpid(),birth(os.getpid())],collection=ident())
    put('state/transfer.json',ticket)
    while ctl.alive(record):
        time.sleep(.2)
    for _ in range(300):
        with lock('guardian') as owner:
            if owner:
                with lock('control') as held:
                    check(held and get('state/transfer.json')==ticket,'unexpected owner')
                    check(read('STATUS.json')['stage']=='collect','phase changed')
                    log('logs/maintenance.jsonl',change='cooperative',ticket=ticket,retained=list(get('state/jobs.json')))
                    Path('state/transfer.json').unlink()
                    ctl.Supervisor(None,preloaded=data).loop()
                    return
        time.sleep(.2)
    raise TimeoutError('R22 guardian ownership')
if __name__=='__main__':
    with lock('transfer-'+str(int(sys.argv[1]))) as ok:
        check(ok,'R22 transition already pending')
        adopt(int(sys.argv[1]))
