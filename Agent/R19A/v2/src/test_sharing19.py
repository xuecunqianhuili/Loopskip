"""Synthetic CPU inputs and private anonymous flocks. Never touch a production lease."""
import contextlib
import datetime as dt
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import sharing19 as s


def anonymous(stack):
    fd = os.memfd_create('synthetic-lock')
    stack.callback(os.close,fd)
    return Path('/proc/self/fd')/str(fd)


@contextlib.contextmanager
def task_lease(task):
    script = """
import sys,fcntl
f = open('/proc/self/fd/'+sys.argv[1],'r+')
fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
print('held',flush=True)
sys.stdin.readline()
"""
    with subprocess.Popen([sys.executable,'-B','-c',script,task.name],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,pass_fds=(int(task.name),),text=True) as child:
        try:
            if child.stdout.readline().strip() != 'held':
                raise RuntimeError('test supervisor did not obtain locks')
            yield child.pid
        finally:
            child.stdin.close()
            child.wait(timeout=10)


class Admission(unittest.TestCase):
    def setUp(self):
        self.stack = st = contextlib.ExitStack()
        self.addCleanup(st.close)
        self.gpu, self.task = anonymous(st), anonymous(st)
        self.sup = sup = st.enter_context(task_lease(self.task))
        uid = 'GPU-12345678-1122-3344-5566-778899aabbcc'
        self.job = dict(domain='robocasa_gr1',stage='score')
        self.dev = dict(id=1,uuid=uid,mode='Default',reserved='R19B',used_mib=50000,free_mib=20000,locks=[],
                        jobs=[dict(owner='external',kind='G',pid=6,memory='3500 MiB'),
                              dict(owner='R19B',kind='C',pid=43,ppid=42,memory='6400 MiB')])
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        self.rec = dict(domain='robotwin',kind='train',args=[],supervisor=sup,pid=42,job='fixture',
                        start=now,heartbeat=now,devices=[dict(id=1,uuid=uid)],peak_mib=7200,since=time.time(),
                        device_policy=s.POLICY,task_lease=str(s.B/'control/robotwin-train.lock'))
        self.status = dict(heartbeat=now,allocation=dict(device_policy=s.POLICY,launching=[]),
                           minimum_mib=dict(train=10240))
        self.release = dict(policy=s.POLICY,time='2026-01-01T00:00:00+00:00')
        self.active = {s.B/'control/robotwin-train.active': self.rec}
        self.meta = {s.B/'STATUS.json':self.status}
        self.env = b'R19_JOB=fixture\0R19B_DEVICE_POLICY=memory_shared_v1\0CUDA_VISIBLE_DEVICES='+uid.encode()+b'\0'
        original_read = Path.read_bytes
        proc = s._proc
        gpu = s.LOCKS/(uid+'.lock')
        self.lease = gpu
        original_identity = s._identity
        original_exists = Path.exists
        st.enter_context(patch.object(s,'_identity',lambda p: original_identity(
            self.gpu if p==gpu else self.task if p.parent==s.B/'control' else p)))
        st.enter_context(patch.object(Path,'exists',lambda p: p==gpu or original_exists(p)))
        st.enter_context(patch.object(Path,'read_bytes',lambda p: self.env if p.name=='environ' else original_read(p)))
        st.enter_context(patch.object(s,'_proc',lambda p:(42,'200') if p==43 else
                                      (sup,'199') if p==42 else proc(p)))
        st.enter_context(patch.object(s,'_supervisor',lambda r:['--resident'] if r['kind']=='text' else []))
        st.enter_context(patch.object(s,'_deployment',return_value=self.release))
        st.enter_context(patch.object(Path,'glob',lambda p,pattern:list(self.active)))
        st.enter_context(patch.object(s,'read',lambda p:self.release if p.name=='sharing_start.json' else self.active[p]))
        st.enter_context(patch.object(s,'maybe',lambda p:self.meta.get(p,{})))
        st.enter_context(patch.object(s,'cooled',return_value=True))
        # An isolated admission baseline for the exact boundary tests.
        st.enter_context(patch.object(s,'required',lambda j,g:21000 if j['stage']=='placement' else 14500))

    def allow(self, value=True, holding=False):
        self.assertEqual(s.shared_candidate(self.dev,self.job,holding),value,
                         s.sharing_reason(self.dev,self.job,holding))

    def invalid(self):
        with self.assertRaises(ValueError):s.peer_headroom(self.dev)
        self.allow(False)

    def test_only_a_takes_uuid_lock(self):
        self.allow()
        self.allow(False,True)
        fd=int(self.gpu.name)
        fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
        self.dev['locks'].append(f'{os.getpid()} {self.lease}')
        self.allow(True,True)
        self.allow(False)
        with self.gpu.open('r+') as other:
            fcntl.flock(other,fcntl.LOCK_SH|fcntl.LOCK_NB)
            self.allow(False,True)
            self.assertEqual(s.peer_headroom(self.dev),1740)
        self.allow(True,True)
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.allow(False,True)
        self.dev['locks'].clear()
        self.allow(False)

    def test_stale_or_wrong_identity(self):
        for change in (dict(device_policy='legacy'),dict(start='',heartbeat='2020-01-01T00:00:00+00:00'),
                       dict(task_lease='other'),dict(since=1),dict(job='retired'),dict(args=['bad']),
                       dict(devices=[dict(id=1,uuid='other')])):
            with patch.dict(self.rec,change):self.invalid()
        with patch.object(s,'_deployment',side_effect=ValueError('old B policy')):self.invalid()
        with patch.object(s,'_holders',return_value=[]):self.invalid()
        with patch.object(self,'env',self.env.replace(b'memory_shared_v1',b'legacy')):self.invalid()
        with patch.dict(self.release,time='2099-01-01T00:00:00+00:00'):self.invalid()
        with patch.dict(self.dev['jobs'][1],ppid=600):self.invalid()
        with patch.dict(self.dev['jobs'][1],memory='N/A'):self.invalid()
        self.dev['jobs'].append(self.dev['jobs'][1])
        self.invalid()

    def test_empty_and_fresh_b_jobs(self):
        self.dev['jobs']=[dict(owner='R19A',pid=7,kind='G',memory='6400 MiB')]
        self.rec.pop('heartbeat')
        self.rec.pop('peak_mib')
        self.assertEqual(s.peer_headroom(self.dev),8140)
        self.allow(False)
        self.active.clear()
        self.assertEqual(s.peer_headroom(self.dev),0)
        self.dev['jobs']=[]
        plan=dict(self.rec,kind='text',args=['--resident'])
        self.status['allocation']['launching']=[plan]
        self.assertEqual(s.peer_headroom(self.dev),12400)
        self.status['allocation']['device_policy']='old'
        self.invalid()

    def test_pending_deduplication(self):
        self.status['allocation']['launching']=[dict(self.rec)]
        self.assertEqual(s.peer_headroom(self.dev),1740)
        self.allow()
        self.active.clear()
        self.invalid()

    def test_multiple_on_one_device(self):
        # One DDP rank plus a resident text encoder, same UUID. The running A
        # process is already reflected in device free memory and is ignored here.
        second=dict(self.rec,kind='text',args=['--resident'],pid=53,supervisor=54,peak_mib=5500)
        self.active[s.B/'control/robotwin-text.active']=second
        text=dict(owner='R19B',kind='C',pid=53,ppid=54,memory='4200 MiB')
        self.dev['jobs'].append(text)
        with patch.object(s,'_verify',return_value=None):
            extra=1740+8200
            self.assertEqual(s.peer_headroom(self.dev),extra)
            self.dev['free_mib']=14500+extra
            self.allow()
            self.dev['free_mib']-=1
            self.allow(False)
            self.dev['jobs'].append(dict(owner='R19A',kind='C',pid=55,memory='4000 MiB'))
            self.assertEqual(s.peer_headroom(self.dev),extra)
            text['memory']='15000 MiB'
            self.assertEqual(s.peer_headroom(self.dev),1740)
            with patch.dict(second,pid=42):self.invalid()

    def test_conflicts(self):
        for change in (dict(mode='Exclusive_Process'),dict(id=2),dict(reserved='R14C'),
                       dict(locks=['123 /tmp/gpu1.lock']),dict(used_mib=1)):
            with patch.dict(self.dev,change):self.allow(False)
        for owner in ('R13A','R13B','R19A'):
            with patch.dict(self.dev['jobs'][0],owner=owner):self.allow(False)
        with patch.dict(self.job,stage='timing'):self.allow(False)
        with patch.object(s,'cooled',return_value=False):self.allow(False)

    def test_peak_and_no_double_margin(self):
        for peak,extra in [(7200,1740),(9000,2600)]:
            self.rec['peak_mib']=peak
            self.assertEqual(s.peer_headroom(self.dev),extra)
            self.dev['free_mib']=14500+extra
            self.allow()
            self.dev['free_mib']-=1
            self.allow(False)
        for domain,kind,args,budget in [('robocasa_gr1','ahead',[],3100),('robotwin','ahead',[],4044),
                                        ('robotwin','text',[],3600),('robotwin','text',['--resident'],12400)]:
            self.assertEqual(s._budget(dict(domain=domain,kind=kind,args=args),{}),budget)
        with patch.dict(self.rec,limit_mib=10600):
            self.assertEqual(s.peer_headroom(self.dev),4200)
        self.dev['free_mib']=20000
        with patch.dict(self.job,stage='placement'):
            self.allow(False)
            self.dev['free_mib']=34000
            self.allow()


if __name__=='__main__':
    unittest.main(verbosity=2)
