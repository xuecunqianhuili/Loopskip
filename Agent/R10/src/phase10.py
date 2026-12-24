from launch10 import *
def phase(tag,cmd):
    with (RUN/(tag+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            e=os.environ.copy()
            if cmd[0]==e['EASY']:e.pop('CUBLAS_WORKSPACE_CONFIG',None)
            save(LOG/(tag+'.json'),dict(phase=tag,state='running',utc=now(),pid=os.getpid()))
            rc=invoke(cmd,e,tag,lock.fileno())
            save(LOG/(tag+'.json'),dict(phase=tag,state=('wait' if rc==75 else 'complete' if not rc else 'blocked'),utc=now(),rc=rc))
            if rc==75:time.sleep(90);continue
            return rc
if __name__=='__main__':sys.exit(phase(sys.argv[1],sys.argv[2:]))
