"""One detached, offline-only controller. An inherited historical controller cannot compete."""
from base19 import *
def main():
    if (CONTROL/'COMPLETE.json').exists():return
    with locked(CONTROL/'controller.lock',False), (B.parent/'control/controller.lock').open('rb') as retired:
        fcntl.flock(retired,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(CONTROL/'pid.json',dict(pid=os.getpid(),start=stamp(),argv=sys.argv,mode='offline_only'))
        while not (CONTROL/'COMPLETE.json').exists():
            start=time.monotonic()
            try:
                p=subprocess.run([sys.executable,'-B','src/cycle19.py'],cwd=B,timeout=150)
                if p.returncode:print('cycle rc',p.returncode,stamp())
            except Exception:traceback.print_exc()
            if (CONTROL/'COMPLETE.json').exists():return
            due=maybe(B/'INSPECTION.json',{}).get('next_due_unix',time.time()+30)
            time.sleep(max(2,min(30-(time.monotonic()-start),due-time.time())))
if __name__=='__main__':
    try:main()
    except BlockingIOError:print('Existing B controller has the lease')
