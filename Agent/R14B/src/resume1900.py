"""Reattach without starting any second controller. Enforce the reduced queue on recovery."""
from resume14 import busy,call,sys,os,read,RT,L,D,C,time,subprocess,fcntl
def service(name,log):
    with (L/log).open('a') as f:
        p=subprocess.Popen([sys.executable,'src/'+name+'.py'],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    return p.pid
def resume():
    scope=read(D/'plans/scope_1900.json')
    if read(C/'acceptance_1900.json',{}).get('status')=='PASS':
        return call('monitor14')
    with (RT/'scope_resume.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not any((D/'results'/k/'spec.json').exists() for k in scope['defer'])
        assert not (RT/'release_deferred').exists()
        for lock,entry,log in [('scope','scope_lock','scope_lock.log'),('lease_policy','lease1900','lease_policy.log'),('release_1900','release1900','release1900.log')]:
            if not busy(lock):
                print('Start',entry,service(entry,log))
                for _ in range(30):
                    if busy(lock):break
                    time.sleep(.25)
                assert busy(lock),entry
        if not busy('master') and not busy('keeper') and not busy('resume'):
            print('Recover with original signatures and deferred locks',service('keeper','keeper.log'))
        call('monitor14')
if __name__=='__main__':resume()
