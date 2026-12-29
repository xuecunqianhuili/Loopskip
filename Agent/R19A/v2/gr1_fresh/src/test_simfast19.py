"""CPU-only synthetic transport and cameras. The only robosuite source executed is its pure NumPy Observable."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import simfast19 as sf

source=sf.timed.AGENT/'R13A/vendor/gr1/robosuite/robosuite/utils/observables.py'
obmod=sf.pinned(source,'83e7bc67745477d207c09c4a5eb86e280909b06531ab7346595a45a84200dcfd')

def exercise(mode,fault=''):
    class Raw:
        def __init__(self):
            self.i=0
            self.frames=[]
            self.control_freq=20
            self.use_camera_obs=True
            self.camera_names=['egoview']
            self.camera_depths=[False]
            self.camera_segmentations=[None]
            self._obs_cache={}
            self.rng=NS(bit_generator=NS(state={'frozen':True}))
            self.sim=NS(data=NS(time=0.,ctrl=np.array([0.])),get_state=lambda:np.array([self.i]))
            @obmod.sensor(modality='image')
            def camera_rgb(cache):
                self.frames.append(self.sim.data.time)
                return np.full((800,1280,3),self.i+1,dtype=np.uint8)
            camera_rgb.__module__='robosuite.environments.robot_env'
            self.camera=obmod.Observable('egoview_image',camera_rgb,sampling_rate=20)
            self._observables={'egoview_image':self.camera}
            self.camera.update(.002,self._obs_cache,force=True)
            self.frames.clear()
        def step(self,a):
            self.i+=1
            for j in range(25):
                self.sim.data.time+=.002
                if fault=='missing' and self.i==12:continue
                self.camera.update(.002,self._obs_cache)
                if fault=='physics':self._obs_cache.get('egoview_image')
            return {},float(self.i==13),fault=='short' and self.i==3,{}
    raw=Raw()
    class Multi:
        n_action_steps=12
        max_episode_steps=720
        video_delta_indices=[-1,0] if fault=='history' else [0]
        state_delta_indices=[0]
        video_horizon=state_horizon=max_steps_needed=1
        unwrapped=NS(env=raw,enable_render=True,render_obs_key='egoview_image')
        env=unwrapped
    Multi.env.unwrapped=Multi.env
    def frame():
        return {sf.VIDEO:raw.camera.obs[None,None,:256,:256,:].copy()}
    class Vector:
        envs=[Multi()]
        def reset(self,seed):
            return frame(),{}
        def step(self,command):
            for _ in range(12):
                raw.step(command)
            return frame(),0,False,False,{}
    class Sim:
        def setup_environment(self,config):return Vector()
    class Link:
        def send(self,packet):
            if packet[0]=='commit':
                self.trace=json.loads((out/'checks/trace-0.json').read_bytes())
        def recv(self):return np.array([3.25])
    client=NS(sim=NS(MultiStepWrapper=Multi),gym=NS(vector=NS(SyncVectorEnv=Vector)),SeededSimulation=Sim)
    transport=NS(Connection=Link)
    sim=NS(_client=lambda:client)
    modules={'mujoco':NS(**{k:lambda:None for k in sf.timed.CALLS})}
    def snapshot(r,cell,i):
        return dict(initial_id_match=r.i==0,rng_match=True,scene_seed_match=True,initial_id='OK',index=r.i)
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        out=Path(tmp)
        (out/'checks').mkdir()
        trace=sf.Trace(mode,0,0,1,out)
        with patch.object(sf,'verify_modules',return_value=None),patch.object(sf.pose,'snapshot',snapshot), \
             patch.dict(sys.modules,{'robosuite.utils.observables':obmod}):
            try:
                trace.install(transport,sim,modules)
                link=transport.Connection()
                vec=sim._client().SeededSimulation().setup_environment(None)
                obs,_=vec.reset(seed=0)
                for i in range(2):
                    image=obs[sf.VIDEO]
                    if fault=='stale' and i:image=np.zeros_like(image)
                    link.send(('plan',0,[],{'video.ego_view':image},'task',{'initial_id':'OK'}))
                    obs,*_=vec.step(link.recv())
                link.send(('commit',0,[],True,24,'horizon'))
                link.recv()
                link.send(('done',))
                return link.trace,raw.frames
            finally:
                trace.restore()

class TestClock(unittest.TestCase):
    def test_discard_only(self):
        original,a=exercise('native')
        fast,b=exercise('fast')
        for key in ('cell','trial','steps','success','termination','poses','controls','plans'):
            self.assertEqual(original[key],fast[key],key)
        self.assertEqual(len(a),24)
        self.assertEqual(a[11::12],b)
        self.assertEqual(fast['counts'],{'real':2,'deferred':22})
        self.assertEqual(list(fast['poses']),['0','1','12'])
        self.assertNotEqual(*fast['plans'])

    def test_fail_closed(self):
        for case,reason in [('history','latest-only'),('physics','depends on intermediate'),
                            ('short','intermediate terminal'),('missing','missing sampled'),
                            ('stale','non-native policy frame')]:
            with self.subTest(case=case), self.assertRaisesRegex(RuntimeError,reason):
                exercise('fast',case)

    def test_drain_only_before_control(self):
        for after in (False,True):
            with self.subTest(after=after):
                probe=sf.Trace('fast',2,3,5,None)
                probe.index=3
                probe.current=dict(plans=['a'] if not after else ['a','b'],controls=[0]*12 if after else [])
                messages=[]
                link=NS(send=messages.append,recv=lambda:None)
                probe.watch_connection(link)
                if after:
                    with self.assertRaisesRegex(RuntimeError,'before first control'):link.recv()
                    self.assertFalse(probe.drained)
                else:
                    self.assertIsNone(link.recv())
                    self.assertTrue(probe.drained)
                    self.assertEqual(probe.completed,0)
                    link.send(('done',))
                    self.assertEqual(messages,[('done',)])
                probe.restore()

    def test_real_source_hashes(self):
        root=sf.timed.AGENT/'R13A/vendor/gr1'
        w=root/'starVLA/examples/simBenchmarks/Robocasa_tabletop/eval_files'
        r=root/'robosuite/robosuite'
        g=root/'robocasa-gr1-tabletop-tasks/robocasa/utils/gym_utils'
        paths={'fixtures.wrapper':w/'wrappers/multistep_wrapper.py','robosuite.utils.observables':source,
               'robosuite.environments.robot_env':r/'environments/robot_env.py',
               'robosuite.environments.base':r/'environments/base.py',
               'robocasa.utils.gym_utils.gymnasium_groot':g/'gymnasium_groot.py',
               'robocasa.utils.gym_utils.gymnasium_basic':g/'gymnasium_basic.py'}
        m=NS(__name__='simulation_env',__file__=w/'simulation_env.py',MultiStepWrapper=NS(__module__='fixtures.wrapper'))
        client=NS(__name__='sim_client',__file__=sf.timed.AGENT.parent/'third_git/LoopedWAM/experiments/robocasa_gr1/sim_client.py',sim=m)
        with patch.dict(sys.modules,{k:NS(__file__=v,__name__=k) for k,v in paths.items()}):
            sf.verify_modules(client)

if __name__=='__main__':
    unittest.main()
