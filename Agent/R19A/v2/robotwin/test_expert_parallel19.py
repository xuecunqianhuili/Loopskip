"""Only CPU fixtures. The native child, physical devices and published split are never opened."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import expert_parallel19 as ep


class TestWorkers(unittest.TestCase):
    def setUp(self):
        ep.verify_generator()
        folder = tempfile.TemporaryDirectory(dir=ep.p.HERE / 'tmp', prefix='cpu-locks-')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        source = self.root / 'test'
        for path in (source / 'tmp', source / 'logs', source / 'dummy' / 'screen'):
            path.mkdir(parents=True)
        self.override = patch.multiple(ep.p, HERE=source, OUT=source/'dummy')
        self.override.start()
        self.addCleanup(self.override.stop)

    def exclusive(self):
        with (ep.p.HERE / 'expert.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError), ep.group_locks(46):
                self.fail('worker overlapped exclusive owner')

    def test_global_and_group(self):
        self.exclusive()
        with ep.group_locks(44):
            with ep.group_locks(45):
                with self.assertRaises(BlockingIOError), ep.group_locks(44):
                    self.fail('duplicate group acquired')
                with self.assertRaises(BlockingIOError):
                    self.exclusive()
        self.exclusive()
        with self.assertRaises(ValueError), ep.group_locks(0):
            self.fail('trusted group reissued')

    def test_child_inherits_locks(self):
        # A tiny stdin reader, with the same pass_fds arrangement as the child.
        with ep.group_locks(61) as fds:
            proc = subprocess.Popen([sys.executable, '-B', '-c', 'import os; os.read(0,1)'],
                                    stdin=subprocess.PIPE, pass_fds=fds)
        try:
            with self.assertRaises(BlockingIOError), ep.group_locks(61):
                self.fail('child still owns group')
            with self.assertRaises(BlockingIOError):
                self.exclusive()
        finally:
            proc.communicate(b'x', timeout=10)
        self.assertEqual(proc.returncode, 0)
        self.exclusive()

    def test_wrong_assignment(self):
        dev = dict(id=4, uuid='test-uuid')
        marker = dict(pid=os.getppid(), worker_pid=os.getpid(), device=dev,
                      job=dict(domain='robotwin', stage='expert', cell=77, gpu=4))
        def read_mock(path):
            return [dev] if path.name=='devices.json' else marker
        with patch.object(ep.p, 'raw', read_mock), patch.dict(os.environ,
                R19A_LEASE='cpu-test-only', CUDA_VISIBLE_DEVICES='test-uuid'):
            self.assertEqual(ep.device_for(4,77), dev)
            with self.assertRaises(ValueError):
                ep.device_for(4,76)
            marker['pid'] = -1
            with self.assertRaises(ValueError):
                ep.device_for(4,77)

    def test_incomplete_and_duplicate(self):
        with patch.object(ep, 'verify_generator'), patch.object(ep, 'device_for', return_value={}), \
                patch.object(ep, 'screen') as start, patch.object(ep.p, 'runtime_check'), \
                patch.object(ep, 'verified_count', side_effect=[1,2,2,0,1,0]):
            ep.run(4,77)
            ep.run(4,77)
            self.assertEqual(start.call_count,1)
            with self.assertRaises(ValueError):
                ep.run(4,78)
            (ep.p.OUT/'READY.json').touch()
            with self.assertRaises(ValueError):
                ep.run(4,79)
            self.assertEqual(start.call_count,2)
            self.assertFalse((ep.p.HERE/'progress.json').exists())
            self.assertFalse((ep.p.OUT/'manifest.jsonl').exists())

    def test_concurrent_scan(self):
        for i in (0,1):
            (ep.p.OUT/'screen'/(ep.p.key(0,i)+'.json')).touch()
        with patch.object(ep, 'scan', side_effect=[
                ValueError('missing earlier ordinal'), (None,None,[2]*100),
                ValueError('missing earlier ordinal'), ValueError('missing earlier ordinal'),
                ValueError('candidate audit mismatch')]):
            self.assertEqual(ep.verified_count(55),2)
            with self.assertRaisesRegex(ValueError,'earlier ordinal'):
                ep.verified_count(55)
            with self.assertRaisesRegex(ValueError,'audit mismatch'):
                ep.verified_count(55)

    def test_unchanged_native_child(self):
        with ep.group_locks(39) as fds, patch.object(ep, 'isolated', return_value={}), \
                patch.object(ep.subprocess, 'Popen') as mock:
            mock.return_value.__enter__.return_value.wait.return_value = 0
            ep.screen({'uuid':'test'},39,fds)
            args,kw = mock.call_args
            self.assertEqual(kw['pass_fds'],fds)
            self.assertEqual(kw['env']['R19A_EXPERT_CHILD'],str(ep.p.HERE/'screen_pose19.py'))
            self.assertEqual(args[0][-1],'39')
            self.assertTrue(Path(kw['cwd']).is_relative_to(ep.p.HERE/'tmp'))
        self.assertFalse(Path(kw['cwd']).exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
