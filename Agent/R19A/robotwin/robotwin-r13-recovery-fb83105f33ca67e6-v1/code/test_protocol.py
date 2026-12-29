"""CPU-only tests in temporary roots. Never create a real scene, gate or score."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import simulator as sim
p = sim.p


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, cls.rows = p.layout()
        cls.cold = [p.signed(p.SOURCE/'selftest'/(p.key(0,i)+'.json')) for i in range(5)]

    def test_layout_and_capture(self):
        p.runtime_check()
        self.assertEqual(len(self.rows), 10000)
        self.assertEqual(self.source['native']['cells'][0], ['adjust_bottle','clean'])
        self.assertEqual(self.source['native']['cells'][3], ['beat_block_hammer','randomized'])
        obs, text, scene = sim.engineering_input()
        self.assertEqual(scene,self.cold[0])
        self.assertEqual(text,self.cold[0]['instruction'])
        self.assertEqual(obs['joint_action']['vector'].shape,(14,))

    def test_scene(self):
        for i, scene in enumerate(self.cold):
            prev = self.cold[i-1] if i else None
            p.validate_scene(self.rows[i],scene,prev)
            corrupt = deepcopy(scene)
            corrupt['fields']['observation']['head_camera']['rgb'][2] = 'f'*64
            with self.assertRaises(ValueError):
                p.validate_scene(self.rows[i],corrupt,prev)
            for key in ('instruction','scene_seed','initial_id','step_limit'):
                with self.assertRaises(ValueError):
                    p.validate_scene(self.rows[i],dict(scene,**{key:'bad'}),prev)
            broken = deepcopy(scene)
            broken['replay']['draw']['before'] = 'a'*64
            del broken['replay']['chain']
            broken['replay']['chain'] = p.digest(broken['replay'])
            with self.assertRaises(ValueError):
                p.validate_scene(self.rows[i],broken,prev)

    def test_replay_guard(self):
        def candidate(script, env, args, seed, i, draw):
            s = self.cold[i]
            if seed in s['replay']['rejected']:
                return None
            draw.update(s['replay']['draw'])
            return s['instruction']
        native = SimpleNamespace(_candidate=candidate, _fingerprint=lambda env: env)
        sim._install_guard(native,self.cold)
        for i, scene in enumerate(self.cold):
            for seed in scene['replay']['rejected']+[scene['scene_seed']]:
                self.assertEqual(native._candidate(None,scene['initial_id'],None,seed,i,{}),
                                 scene['instruction'] if seed == scene['scene_seed'] else None)
        with self.assertRaises(ValueError):
            native._candidate(None,None,None,4300008,5,{})
        wrong = SimpleNamespace(_candidate=lambda *args: 'unexpected acceptance')
        sim._install_guard(wrong,self.cold)
        with self.assertRaises(ValueError):
            wrong._candidate(None,None,None,p.FIRST,0,{})

    def test_append_only(self):
        with tempfile.TemporaryDirectory(dir=p.HERE/'verify/tmp') as temp:
            d = Path(temp)
            bank = d/'test_bank'
            bank.mkdir()
            out = d/'test_out'
            with patch.multiple(p, OUT=out, BANK=bank, LATEST=out/'test_head.json'):
                def bind(i):
                    f = p.SOURCE/'selftest'/(p.key(0,i)+'.json')
                    (bank/f.name).write_bytes(f.read_bytes())
                bind(0)
                prefix1 = p.import_bank(self.rows)
                self.assertEqual(prefix1['verified_scenes'],1)
                bind(2)
                with self.assertRaises(ValueError):
                    p.import_bank(self.rows)
                bind(1)
                prefix2 = p.import_bank(self.rows)
                self.assertEqual(prefix2['verified_scenes'],3)
                self.assertNotEqual(prefix1['index'],prefix2['index'])
                idx = sim._selected(prefix2['index'])
                old = sim._selected(prefix1['index'])
                self.assertEqual(sim._expected(old,0,0),self.cold[0])
                self.assertEqual(sim._expected(idx,0,2),self.cold[2])
                with self.assertRaises(ValueError):
                    sim._expected(idx,0,3)
                with patch.object(sim,'protocol',return_value={}):
                    self.assertEqual(sim.check_scene('000-002', self.cold[2]),p.digest(self.cold[2]))
                    with self.assertRaises(ValueError):
                        sim.check_scene('000-002',self.cold[1])
                    device = p.raw(p.A/'checks/devices.json')[0]
                    with patch.object(p,'BANK',(p.SOURCE/'full').resolve()):
                        env = sim.prepare(d/'runtime',device)
                    self.assertEqual(env['R13_SIM_UUID'],device['uuid'])
                    self.assertTrue((d/'runtime/src/bridge.py').samefile(p.HERE/'simulator.py'))
                    self.assertTrue((d/'runtime/src/twin_env.sh').samefile(p.B/'eval_lease/sim_env.sh'))
                    self.assertTrue((d/'runtime/env/twin/bin/python').samefile(p.ENV))
                f = bank/'000-002.json'
                f.unlink()
                with self.assertRaises(ValueError):
                    p.import_bank(self.rows)
                self.assertEqual(p.raw(p.LATEST),prefix2)

if __name__ == '__main__':
    os.umask(0o077)
    unittest.main(verbosity=2)
