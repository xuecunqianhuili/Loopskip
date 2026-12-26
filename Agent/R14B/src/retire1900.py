"""Release idle R14B supervisors once all retained cases and the audit have finished."""
from edition1900 import *
from resume14 import busy
import signal,sys

def idle(proc,cmd):
    folder=Path('/proc',str(proc))
    assert folder.stat().st_uid==os.getuid()
    assert (folder/'cwd').resolve()==D
    assert (folder/'cmdline').read_bytes().split(b'\0')==[os.environ['EASY'].encode(),f'src/{cmd}.py'.encode(),b'']
    assert os.getpgid(proc)==proc
    return not (folder/'task'/str(proc)/'children').read_text().strip()

def retire():
    assert __debug__ and time.time()>=limit
    v=read(C/'acceptance_1900.json')
    assert v['status']=='PASS' and v['episodes']==14000 and v['waves']==3500 and set(v['cases'])==set(order)
    assert digest(C/'closed_1900.json')==v['audit'] and not (C/'acceptance.json').exists()
    assert read(RT/'scope_tick.json')['queue']==[] and not read(RT/'owners.json')
    assert not any((R/c/'spec.json').exists() for c in scope['defer'])
    assert all(read(R/c/'run.json')['waves']==500 for c in ('F60','U90','P90-B','P42'))
    assert all(not busy(x) for x in order+['bench','review','resume','verify','release_1900']+['gpu'+str(i) for i in range(8)])
    assert busy('scope') and all(busy(c) for c in scope['defer'])
    events=[]
    for role,cmd in [('keeper','keeper'),('master','controller')]:
        if not busy(role):continue
        info=read(RT/(role+'.json'))
        assert info==scope[role]
        if role=='master':assert info['source']==digest(D/'src/controller.py')
        pid=info['pid']
        for _ in range(50):
            if idle(pid,cmd):break
            time.sleep(0.25)
        assert idle(pid,cmd) and busy(role) and not read(RT/'owners.json')
        # Only idle bookkeeping loops remain. No process groups or workers signaled.
        os.kill(pid,signal.SIGINT)
        for _ in range(60):
            if not busy(role):break
            time.sleep(.25)
        assert not busy(role)
        events.append(dict(bjt=bj(),cmd=cmd,pid=pid,children=0,reason='scoped queue empty, idle supervisor',signal='SIGINT'))
        write(L/'retire1900.json',events)
    assert not busy('master') and not busy('keeper')
    (RT/'release_deferred').touch(exist_ok=False)
    for _ in range(60):
        if not busy('scope') and not busy('lease_policy'):break
        time.sleep(.25)
    assert not busy('scope') and not busy('lease_policy') and not any(busy(c) for c in scope['defer'])
    events.append(dict(bjt=bj(),source='release_deferred',status='leases released'))
    write(L/'retire1900.json',events)
    print(events)
if __name__=='__main__':retire()
