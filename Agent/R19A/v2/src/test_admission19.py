"""CPU-only tests of private file descriptors and synthetic GR1 reservations."""
from contextlib import ExitStack
import fcntl
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import admission19 as a
from base19 import A, canon, now, read
import pressure19


class TestAdmission(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=A/'tmp',prefix='cpu-admission-')))
        stack.enter_context(patch.object(a, 'LOCKS', tmp))
        stack.enter_context(patch.object(pressure19, 'DIRECTORY', tmp/'pressure'))
        stack.enter_context(patch.object(a.peer, 'PROC', tmp/'proc'))
        self.known = stack.enter_context(patch.object(a.peer, '_records', return_value=([], [], {})))
        self.check_command = stack.enter_context(patch.object(a.peer, '_supervisor', return_value=[]))
        self.uid = 'GPU-01010101-0101-0101-0101-010101010101'
        self.card = dict(id=1, uuid=self.uid)
        self.dev = dict(**self.card, free_mib=26000, jobs=[
            dict(owner='R19A', pid=110, ppid=100, memory='7200 MiB'),
            dict(owner='R19A', pid=110, ppid=100, memory='7050 MiB'),
            dict(owner='R19A', pid=111, ppid=110, memory='1200 MiB'),
            dict(owner='R19B', pid=200, ppid=199, memory='5500 MiB')])
        self.first = dict(pid=100, worker_pid=110, birth='111', device=self.card,
                          job=dict(domain='robocasa_gr1',stage='score'), peak_mib=9500)
        self.new = dict(pid=101, birth='121', device=self.card,
                        job=dict(domain='robocasa_gr1',stage='gate'))
        self.pub, self.other = tmp/'A.json', tmp/'B.json'
        self.plan = dict(supervisor=199, domain='robocasa_gr1', kind='train', devices=[self.card])

    def peer_doc(self, **fields):
        doc = dict(owner='B',domain='robocasa_gr1',policy='memory_shared_v1',
                   share_ready=True, heartbeat=now(), expires=time.time()+180,
                   active=[], launching=[], pressure={self.uid:dict(shortfall_mib=10100)},
                   uncommitted_mib={self.uid:12345})
        doc.update(fields)
        self.other.write_text(canon(doc))
        return self.other.read_bytes()

    def test_exclusive_short_lock(self):
        with self.assertRaises(ValueError):
            a.publish([])
        with a.transaction():
            with self.assertRaises(BlockingIOError), a.transaction():
                self.fail('nested admission')
            with (a.LOCKS/'admission.lock').open('a') as second:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (a.LOCKS/'admission.lock').open('a') as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError), a.transaction():
                self.fail('acquired while peer held lock')
        with a.transaction():
            a.publish([])
        self.assertEqual(read(self.pub)['jobs'],[])

    def test_prelaunch_and_live(self):
        other = self.peer_doc()
        with a.transaction():
            doc = a.publish([self.first,self.new], devices=[self.dev])
        self.assertEqual(doc, read(self.pub))
        self.assertTrue(doc['share_ready'] and doc['peer_share_ready'])
        self.assertEqual(len(doc['active']),1)
        self.assertEqual(len(doc['launching']),1)
        self.assertEqual(doc['gpus'][self.uid]['used_mib'],8400)
        self.assertEqual(doc['gpus'][self.uid]['budget_mib'],9500+8300)
        self.assertEqual(doc['uncommitted_mib'][self.uid],1100+8300)
        self.assertEqual(doc['gpus'][self.uid]['extra_mib'],1100+8300)
        self.assertEqual(self.other.read_bytes(),other)
        with a.transaction():
            doc = a.publish([self.first])
        self.assertEqual(doc['uncommitted_mib'][self.uid],9500)
        with a.transaction():
            a.publish([],devices=[self.dev])
        self.assertEqual(read(self.pub)['uncommitted_mib'][self.uid],0)

    def test_keep_old_on_failure(self):
        with a.transaction():
            old = a.publish([self.first])
            with self.assertRaises(OSError), patch.object(a.os,'replace',side_effect=OSError('synthetic')):
                a.publish([])
            self.assertEqual(old, read(self.pub))
            self.assertFalse(list(a.LOCKS.glob('.A-*')))
            with self.assertRaises(ValueError):
                a.publish([self.first,self.first])
        self.assertEqual(old,read(self.pub))

    def test_timer(self):
        self.new['job']['stage']='timing'
        with a.transaction():
            with self.assertRaises(ValueError):
                a.publish([self.new,self.first],devices=[self.dev])
            doc = a.publish([self.new],devices=[self.dev])
            self.assertTrue(doc['gpus'][self.uid]['exclusive'])

    def test_absent_or_expired(self):
        self.assertFalse(a.peer_ready())
        self.assertEqual(a.pending_extra(self.dev),0)
        self.peer_doc(launching=[self.plan],expires=time.time()-1)
        self.assertFalse(a.peer_ready())
        self.assertEqual(a.pending_extra(self.dev),0)
        self.known.assert_not_called()

    def test_live_pending_per_uuid(self):
        (a.peer.PROC/'199').mkdir(parents=True)
        self.peer_doc(launching=[self.plan], active=[dict(self.plan,limit_mib=8140,peak_mib=6542)],
                      jobs=[dict(**self.card,supervisor=199,budget_mib=8140,used_mib=6542,
                                 extra_mib=1598,exclusive=False)])
        self.assertEqual(a.pending_extra(self.dev),8140)
        self.assertEqual(a.pending_extra(dict(uuid='GPU-alternate',id=0)),0)
        self.known.return_value=([self.plan],[],{})
        self.assertEqual(a.pending_extra(self.dev),0)
        self.known.return_value=([],[self.plan],{})
        self.assertEqual(a.pending_extra(self.dev),0)

    def test_pending_before_status(self):
        self.peer_doc(launching=[self.plan])
        self.assertEqual(a.pending_extra(self.dev),0)  # supervisor no longer exists
        (a.peer.PROC/'199').mkdir(parents=True)
        self.assertEqual(a.pending_extra(self.dev),8000)
        self.check_command.return_value=['--resident']
        self.peer_doc(launching=[dict(self.plan, kind='text')])
        self.assertEqual(a.pending_extra(self.dev),12400)
        self.check_command.side_effect=ValueError('wrong supervisor')
        with self.assertRaisesRegex(ValueError,'supervisor'):
            a.pending_extra(self.dev)

    def test_no_pressure_double_count(self):
        self.peer_doc()
        self.assertEqual(a.pending_extra(self.dev),0)
        self.peer_doc(launching=[dict(self.plan, devices=[dict(self.card,id=0)])])
        with self.assertRaises(ValueError):
            a.pending_extra(self.dev)


if __name__ == '__main__':
    unittest.main(verbosity=2)
