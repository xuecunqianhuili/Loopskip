"""External supervisor. Do not reassign work held by a surviving case controller."""
from resume14 import *
def run():
    lock=(RT/'keeper.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    write(RT/'keeper.json',dict(pid=os.getpid(),started=bj()))
    while not (C/'acceptance.json').exists():
        if busy('master') or busy('resume') or busy('verify'):
            time.sleep(60)
            continue
        if (C/'bench.json').exists() and all((D/'results'/c/'run.json').exists() for c in read(D/'plans/frozen.json',{}).get('priority',())):
            call('progress')
            if (D/'src/delivery.ready').exists():
                print(bj(),'full audit started',flush=True)
                rc=subprocess.call(['bash','reproduce_commands.sh','verify'])
                print(bj(),'audit return code',rc,flush=True)
                if rc:
                    write(C/'audit_error.json',dict(at=bj(),code=rc))
                return
            time.sleep(60)
            continue
        print(bj(),'checking signatures before recovery',flush=True)
        result=subprocess.call([sys.executable,'src/resume14.py','resume'])
        print(bj(),'recovery code',result,flush=True)
        time.sleep(120 if result else 60)
if __name__=='__main__':run()
