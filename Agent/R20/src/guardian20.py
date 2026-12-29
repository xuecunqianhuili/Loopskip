"""Restart a missing R20 supervisor only. A live supervisor owns the advisory lock."""
from common20 import *
from control20 import born
def recover():
    if Path('state/STOP').exists():return
    main=get('state/control.json')
    if not main or born(main['pid'])!=main['birth']:
        with open('logs/control.log','a') as log:
            subprocess.Popen([sys.executable,'-Bu','src/control20.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
if __name__=='__main__':
    with lock('guardian') as ok:
        if ok:
            put('state/guardian.json',dict(pid=os.getpid(),birth=born(os.getpid())))
            while not Path('state/done.json').exists():
                recover();time.sleep(30)
