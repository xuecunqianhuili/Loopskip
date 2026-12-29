"""Local CPU scheduling tests, no CUDA context, no real lease or task start."""
from base19 import *
import resource19 as rg
import tempfile
from unittest.mock import patch
def test():
    with tempfile.TemporaryDirectory(dir=B/'tmp') as temp:
        tmp=Path(temp);rg.LOCKS=tmp
        devices=[dict(id=i,uuid='GPU-test-'+str(7-i),free_mib=80000,used_mib=0,sm=0,processes=[],jobs=[],reserved=False,
            r13=None,r19=None,idle=True) for i in range(8)]
        def cards():
            h=held()
            return [dict(g,r19=owner(tmp/(g['uuid']+'.lock'),h)) for g in devices]
        rg.live=cards
        rg.peer_need=lambda:2
        assert rg.priority(cards())==([0,1,2,3,4,5],[6,7])
        for i in [0,1,5,6,7]:devices[i].update(idle=False,r13=23)
        assert rg.priority(cards())==([2,3],[4])
        group=[devices[2],devices[3]]
        with locked(tmp/'GPU-test-5.lock',False):
            try:
                with rg.lease(group):raise AssertionError('failed group entered')
            except BlockingIOError:pass
            assert cards()[3]['r19'] is None
        devices[3]['processes']=[dict(owner='external')]
        try:
            with rg.lease(group):raise AssertionError('unlocked renderer ignored')
        except BlockingIOError:pass
        assert not any(g['r19'] for g in cards())
        devices[3]['processes']=[]
        with rg.lease(group) as fds:
            assert [Path('/proc/self/fd',str(fd)).resolve().name for fd in fds]==['GPU-test-4.lock','GPU-test-5.lock']
            body='import os,sys,fcntl; assert all("FLOCK" in open("/proc/self/fdinfo/"+i).read() for i in sys.argv[1:])'
            subprocess.run([sys.executable,'-B','-c',body,*map(str,fds)],pass_fds=fds,check=True)
        assert not any(g['r19'] for g in cards()) and len(list(tmp.glob('*.lock')))==2
        rg.peer_need=lambda:0
        assert rg.priority(cards())==([2,3,4],[])
    print(stamp(),'PASS CPU mock, sorted group, conflict unwind, renderer rejection, child FD inheritance, priority')
if __name__=='__main__':test()
