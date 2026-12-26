"""Hold the existing per-case locks for the six deferred jobs. No worker or job launches."""
from progress import *
import fcntl
def run():
    lock=(RT/'scope.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    scope=read(D/'plans/scope_1900.json')
    paused=scope['defer']
    leases=[]
    for k in paused:
        assert not (R/k/'spec.json').exists()
        f=(RT/f'{k}.lock').open('a')
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        leases.append(f)
    write(RT/'scope_locks.json',dict(start=bj(),pid=os.getpid(),blocked=paused))
    while not (RT/'release_deferred').exists():time.sleep(5)
if __name__=='__main__':run()
