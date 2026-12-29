"""CPU-only fixtures. Do not import the simulator, OpenGL, CUDA, torch or MuJoCo."""
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import timed_sim19 as probe

# In-memory test doubles get imported by a tiny stand-in for the original launcher.
ENTRY = '''
import sys
import gr1_sim
from fixture19 import calls, marker
native = gr1_sim._client
def prepare_mjcf():
    calls.append('prepare')
    client = native()
    gr1_sim._client = native
    return client
gr1_sim._client = prepare_mjcf
import bridge
if __name__ == '__main__':
    bridge.main()
'''
FAKE_BRIDGE = '''
from fixture19 import calls, marker, response, message, Link
import gr1_sim
import sys
Connection = Link
def main():
    calls.append(('main',sys.argv[:]))
    link = Connection(int(sys.argv[1]))
    client = gr1_sim._client()
    env = client.SeededSimulation().setup_environment(marker)
    assert env.reset(seed=0) is marker
    assert link.send(message) is marker
    assert link.recv() is response
    assert env.step(response) is marker
    assert link.send(('commit',marker)) is marker
    assert link.recv() is response
    assert link.send(('done',)) is marker
    calls.append('exit')
'''
FAKE_SIM = '''
import fixture19
def _client():
    fixture19.calls.append('original')
    return fixture19.client
'''

class Fixtures(unittest.TestCase):
    def test_pins(self):
        for file in probe.PINNED:
            p=probe.AGENT/('R13A/src' if file in ('bridge.py','gr1_sim.py') else
                           'R13B/robocasa_gr1/official_e_fp32/eval')/file
            probe.check_file(p,p)
        with self.assertRaises(RuntimeError):
            probe.check_command(['sim_entry.py','12','gr1','task','tabletop','3','0','full'])

    def test_forwarding(self):
        marker,response=object(),object()
        calls=[]
        message=('plan',marker)
        class Link:
            def __init__(self,fd):
                calls.append(('fd',fd))
            def send(self,obj):
                if obj[0]=='plan':
                    assert obj is message
                calls.append(obj[0])
                return marker
            def recv(self):
                calls.append('recv')
                return response
        def native(name):
            def call(value, *, ident):
                assert value is marker and ident is response
                calls.append(name)
                return marker
            return call
        mj = SimpleNamespace(**{k:native(k) for k in probe.CALLS})
        before = vars(mj).copy()
        class Vec:
            def reset(self,*,seed):
                assert seed==0
                calls.append('reset')
                return mj.mjr_render(marker,ident=response)
            def step(self,cmd):
                assert cmd is response
                calls.append('step')
                for name in probe.CALLS:
                    assert getattr(mj,name)(marker,ident=response) is marker
                return marker
        class Sim:
            def setup_environment(self,config):
                assert config is marker
                calls.append('setup')
                return Vec()
        orig_reset=Vec.reset
        client=SimpleNamespace(SeededSimulation=Sim,gym=SimpleNamespace(vector=SimpleNamespace(SyncVectorEnv=Vec)))
        fixture=SimpleNamespace(client=client,calls=calls,marker=marker,message=message,response=response,Link=Link)
        with tempfile.TemporaryDirectory(dir=probe.HERE) as tmp:
            base=Path(tmp)
            for name,src in [('entry.py',ENTRY),('bridge.py',FAKE_BRIDGE),('gr1_sim.py',FAKE_SIM)]:
                (base/name).write_text(src)
            alias=base/'private'
            alias.mkdir()
            alias=alias/'bridge.py'
            alias.symlink_to(base/'entry.py')
            args=[str(alias),'23','gr1','gr1_unified/fake','tabletop','5','4','full']
            timers=probe.Timings()
            env=dict(os.environ)
            rng=random.getstate()
            meta=sys.meta_path[:]
            paths=sys.path[:]
            argv=sys.argv[:]
            with patch.dict(sys.modules,{'mujoco':mj,'fixture19':fixture}):
                probe.execute(args,base/'bridge.py',timers)
                self.assertIs(sys.modules['bridge'].Connection,Link)
                self.assertEqual(sys.modules['gr1_sim']._client.__name__,'_client')
            self.assertEqual(sys.meta_path,meta)
            self.assertEqual(sys.path,paths)
            self.assertEqual(sys.argv,argv)
            self.assertEqual(dict(os.environ),env)
            self.assertEqual(random.getstate(),rng)
        self.assertEqual(calls,[('main',args),('fd',23),'prepare','original','setup','reset','mjr_render',
                                'plan','recv','step',*probe.CALLS,'commit','recv','done','exit'])
        self.assertIs(Vec.reset,orig_reset)
        self.assertEqual(vars(mj),before)
        report=json.loads(json.dumps(timers.report(True,1000000000)))
        self.assertTrue(report['linked'] and report['prepared'] and report['returned'])
        self.assertFalse(report['scored'])
        expected=['setup','reset','reset.mjr_render','step',*('step.'+k for k in probe.CALLS),
                  'ipc.send_plan','ipc.recv_plan','ipc.send_commit','ipc.recv_commit','ipc.send_done']
        self.assertEqual(set(expected),set(report['count_and_ms']))
        for count,ms in report['count_and_ms'].values():
            self.assertEqual(count,1)
            self.assertGreaterEqual(ms,0)

    def test_exception_identity(self):
        class Stop(BaseException):pass
        original=Stop()
        def trigger(*args,**kwargs):
            raise original
        m=SimpleNamespace(mj_step=trigger)
        timing=probe.Timings()
        timing.wrap_native(m,'mj_step')
        with self.assertRaises(Stop) as err:
            m.mj_step()
        self.assertIs(err.exception,original)
        self.assertEqual(timing.counts['other.mj_step'][0],1)
        timing.restore()
        self.assertIs(m.mj_step,trigger)

if __name__=='__main__':
    unittest.main()
