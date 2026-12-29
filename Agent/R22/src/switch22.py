"""One-time transition from the non-reloadable controller without sending signals."""
from common22 import *
import subprocess
target=int(sys.argv[1])
source=read('state/supervisor.json')
check(source['pid']==target and source['birth']==birth(target) and not source['formal'],'source')
marker=Path('state/STOP')
check(not marker.exists(),'existing stop request')
while birth(target)==source['birth']:
    s=read('STATUS.json')
    check(s['control']==target and s['collection']==ident(),'controller changed')
    live={k:j for k,j in read('state/jobs.json').items() if j['birth'] and birth(j['pid'])==j['birth']}
    if not any(Path('state/dispatch').glob('*.json')) and not any('stop_requested' not in j for j in live.values()):
        if time.time()-s['ts']<3:
            note=dict(old=target,owner=os.getpid(),birth=birth(os.getpid()),reason='idle scheduling migration',ts=time.time())
            put(marker,note,True)
            print('Idle handoff requested',note,flush=True)
            while birth(target)==source['birth']:time.sleep(.3)
            check(read(marker)==note and not get('state/jobs.json'),'idle handoff')
            while True:
                with lock('guardian') as free:
                    if free:break
                time.sleep(.3)
            marker.unlink()
            put('state/idle_transition.json',note)
            break
    time.sleep(.4)
while not Path('state/equal_launch.json').is_file():time.sleep(1)
check(read('state/equal_launch.json')['collection']==ident(),'signature')
subprocess.run(['bash','launch.sh'],check=True)
