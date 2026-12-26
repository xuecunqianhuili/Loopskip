from controller import *
lock=open(RT/'keeper.lock','a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:sys.exit()
write(RT/'keeper.json',dict(pid=os.getpid(),started=bj()))
while not (CHECK/'acceptance.json').exists():
    if busy('master') or busy('verify'):
        time.sleep(30)
        continue
    rc=subprocess.call([sys.executable,'src/controller.py'])
    if rc==0:
        rc=subprocess.call(['bash','reproduce_commands.sh','verify'])
        if rc:write(RT/'audit_error.json',dict(time=bj(),rc=rc))
        else:break
    time.sleep(60)
