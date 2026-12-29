"""CPU-only lease tests with fabricated capacity, private file handles and no model imports."""
from resource19 import *
import resource19 as sched
import tempfile
import tune19 as tune
from unittest.mock import patch
def test():
    def fake(n,used=0,taken=0):
        return [dict(id=i,uuid='GPU-'+str(7-i),r19=None if i>=used else 100+i,
                     free_mib=16000 if i<n else 1000,mode='Default',r13=None,reserved=False,
                     processes=([dict(owner='R19B',kind='C')] if i<used else
                                [dict(owner='R19A',kind='C')] if i>=n-taken and i<n else [])) for i in range(8)]
    with patch.object(sched,'peer',return_value=(2,[])),patch.object(sched,'maybe',return_value={'required_mib':{'train':12500}}):
        for n in range(9):
            free,a=sched.priority(fake(n))
            assert len(a)==min(n,2 if n==8 else 1) and free==list(range(n-len(a)))
        for n in range(4,9):
            assert len(sched.priority(fake(n,1))[1])==2
            assert len(sched.priority(fake(n,1,1))[1])==2
            assert len(sched.priority(fake(n,1,2))[1])==2
        rows=fake(8,2,2);rows[2].update(r13=204);rows[3].update(reserved=True)
        rows[4]['processes']=[dict(owner='R19A',kind='G')]
        assert sched.priority(rows)[0]==[5]
    assert tune.width('robocasa_gr1',0,False) in (1,2,4)
    with tempfile.TemporaryDirectory(dir=B/'tmp') as root,patch.object(sched,'LOCKS',Path(root)),patch.object(sched,'peer',return_value=(0,[])):
        def live_test():
            data=fake(8)
            for g in data:g['r19']=owner(sched.LOCKS/(g['uuid']+'.lock'),held())
            return data
        with patch.object(sched,'live',side_effect=live_test):
            req=fake(8)[:2]
            with locked(Path(root)/'GPU-7.lock',False):
                try:
                    with sched.lease(req,10240):raise AssertionError('allowed conflicting group')
                except BlockingIOError:pass
                assert owner(Path(root)/'GPU-6.lock',held()) is None
            with sched.lease(req,10240) as fds:
                assert len(fds)==2 and all(g['r19']==os.getpid() for g in live_test()[:2])
            assert all(g['r19'] is None for g in live_test()[:2])
            with patch.object(sched,'live',return_value=fake(0)):
                try:
                    with sched.lease(req,10240):raise AssertionError('unavailable memory')
                except BlockingIOError:pass
            assert all(g['r19'] is None for g in live_test()[:2])
    print(stamp(),'PASS: allocation, isolated group contention, release and post-lock recheck')
if __name__=='__main__':test()
