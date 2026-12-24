"""Standby for the supervisor, not a second training controller."""
import datetime as dt
from master10 import *
def monitor():
    missed=0;retried=0
    while True:
        d=get(OUT/'STATUS.json')
        if d.get('stage') in ('COMPLETE','PENDING_B1'):
            assert digest(OUT/'RETURN.md')==read(C/'final_validation.json')['report_sha256']
            print(now(),'terminal report verified');return
        if busy('run'):
            missed=0
        else:
            missed+=1
        if missed>=2:
            reason=str(d.get('stall'))
            infrastructure=any(k in reason for k in ('TimeoutExpired','nvidia-smi','calledprocesserror','interrupted, check logs/stage.json','G4_C3 interrupted'))
            if d.get('stage')=='BLOCKED' and not infrastructure:
                print(now(),'application error requires diagnosis',reason)
                return
            if retried>=3:
                print(now(),'supervisor failed repeatedly. Check logs/monitor.log')
                return
            if d.get('stage')=='BLOCKED' and 'interrupted' in reason and get(LOG/'stage.json').get('stage')=='BLOCKED':
                print(now(),'driver stopped, requires diagnosis')
                return
            print(now(),'recovering lost supervisor',d.get('stage'))
            with (LOG/'monitor.log').open('ab') as f:
                subprocess.Popen(['bash','reproduce_commands.sh','resume'],stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
            retried+=1;missed=0
        time.sleep(65)
if __name__=='__main__':
    with (RUN/'sentry.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(now(),'started',os.getpid())
        monitor()
