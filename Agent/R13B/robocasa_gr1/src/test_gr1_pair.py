"""CPU-only control flow tests. No simulator, no policy, no writes to a run or results."""
import unittest
from unittest.mock import Mock, patch
import gr1_pair as w


class Queue(unittest.TestCase):
    def test_dispatch(self):
        for case in ('F active','F verifying','F drift','E active','E complete','E blocked','E absent','stop'):
            with self.subTest(case=case):
                self.check_dispatch(case)

    def check_dispatch(self,case):
        states=dict(F={'stage':{'F active':'RUNNING','F drift':'UNSTABLE'}.get(case,'COMPLETE')},
                    E={'stage':{'E active':'RUNNING','E complete':'COMPLETE','E blocked':'BLOCKED'}.get(case)})
        def busy(name):
            return (name=='super' and case in ('F verifying','F active')) or (name=='eval' and case=='E active')
        proc=Mock()
        verify=Mock()
        with patch.multiple(w,check_capacity=Mock(),maybe=lambda f,default=None:default,plan=lambda:({},{}),busy=busy,publish=Mock(),stopped=Mock(side_effect=[case=='stop',False,True]),
                observe=lambda k,n:states[k],finished=lambda k,row:row['stage']=='COMPLETE',
                verify_pair=verify,write=Mock(),read=lambda f:dict(stage='DONE')), \
                patch.object(w.subprocess,'Popen',proc),patch.object(w.L,'seal'),patch.object(w.time,'sleep',side_effect=StopIteration), \
                patch('pathlib.Path.open',unittest.mock.mock_open()),patch('pathlib.Path.mkdir'),patch.object(w,'sha',return_value='mock'):
            try:
                w.run()
            except StopIteration:
                self.assertNotIn(case,('E blocked','F drift','E complete','stop'))
            except (ValueError,RuntimeError):
                self.assertIn(case,('F drift','E blocked'))
            self.assertEqual(proc.call_count,int(case=='E absent'))
            if proc.called:
                self.assertEqual(proc.call_args.args[0],w.BASELINE)
                self.assertTrue(proc.call_args.kwargs['start_new_session'])
            self.assertEqual(verify.call_count,int(case=='E complete'))

    def test_verification_order(self):
        observed=[]
        def verify(cmd,check):
            observed.append(cmd)
        with patch.object(w.subprocess,'run',verify),patch.object(w.L,'load',side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                w.verify_pair()
        self.assertEqual(observed,[[*w.RUN,'verify','--verify-baseline'],[*w.RUN,'verify']])

    def test_lock(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory(dir=w.D/"tmp") as t, patch.object(w,"R",Path(t)):
            with w.locked(w.R/"pair.lock", False):
                self.assertTrue(w.busy("pair"))
            self.assertFalse(w.busy("pair"))

if __name__=='__main__':
    unittest.main()
