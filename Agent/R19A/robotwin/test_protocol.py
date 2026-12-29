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
        from cpu.read_twin import engineering_input
        obs, text, scene = engineering_input()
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


    def test_layout(self):
        doc,rows=p.development()
        self.assertEqual(doc['scene_source'],str(p.DEV/'manifest.jsonl'))
        self.assertEqual(doc['split'],'dev200_v1')
        self.assertNotIn('prefix_head',doc)
        self.assertEqual(len(rows),200)
        self.assertEqual([r['condition'] for r in rows],(['clean']*2+['randomized']*2)*50)
        self.assertEqual([(r['cell'],r['trial']) for r in rows],[divmod(i,2) for i in range(200)])
        self.assertEqual(p.signed(p.OUT/'layout.json'),rows)

    def registry_fixture(self):
        # Synthetic in-memory fixtures only. They cannot reach production registration.
        _,rows=p.development()
        records=[]
        prev=None
        for row in rows:
            k=row['trial']
            scene=deepcopy(self.cold[k])
            scene['step_limit']=row['limit']
            replay=scene['replay']
            replay.update(task=row['task'],condition='demo_'+row['condition'],
                          previous=prev if k else None)
            replay.pop('chain')
            prev=replay['chain']=p.digest(replay)
            records.append(dict(row,scene=scene,scene_sha256=p.digest(scene)))
        return records, rows

    def test_source_signature(self):
        records,rows=self.registry_fixture()
        desc=dict(split=p.SPLIT,H=32,E=24,env_seed=42,noise_seed=42,instruction_mode='unseen')
        refs={'source_manifest':dict(path=str(p.DEV/'manifest.jsonl'),sha256='a'*64)}
        info=dict(manifest=str(p.DEV/'manifest.jsonl'),manifest_sha256='a'*64,status='READY',
                  split=p.SPLIT,protocol=desc,protocol_signature=p.digest(desc),command='unit test only',
                  counts=dict(total=200,clean=100,randomized=100))
        proof,scenes=p.validate_source(info,rows,refs,records)
        self.assertEqual(len(scenes),200)
        self.assertEqual(proof['protocol_signature'],p.digest(desc))
        for change in (dict(protocol_signature='f'*64),dict(manifest='../fallback'),dict(split='other'),
                       dict(counts=dict(total=200,clean=101,randomized=99)),dict(manifest_sha256='f'*64),
                       dict(command=''),dict(H=12)):
            with self.assertRaises(ValueError):
                p.validate_source(dict(info,**change),rows,refs,records)

    def test_dev200_registry(self):
        records,rows=self.registry_fixture()
        def parse(lines):
            return p.registry(lines,rows,'b'*64)
        self.assertEqual(len(parse(records)),200)
        self.assertEqual(parse(records)['000-000'],self.cold[0])
        for bad in (records[:-1],records+[records[0]],[records[0]]+records[:-1]):
            with self.assertRaises(ValueError):
                parse(bad)
        for mut in (dict(mode='randomized'),dict(env_seed=13),dict(noise_seed=0),dict(E=12),
                    dict(split='other'),dict(scene_sha256='a'*64),dict(trial=2),dict(cell=100)):
            with self.assertRaises(ValueError):
                parse([dict(records[0],**mut)]+records[1:])
        mutated=deepcopy(records[0]['scene'])
        mutated['fields']['joint_action']['vector'][2]='b'*64
        with self.assertRaises(ValueError):
            parse([dict(records[0],scene=mutated,scene_sha256=p.digest(mutated))]+records[1:])

    def test_pending_only(self):
        with tempfile.TemporaryDirectory(dir=p.HERE/'verify/tmp') as tmp:
            d=Path(tmp)
            with patch.multiple(p, DEV=d/'source', OUT=d/'destination', PUB=d/'publication'):
                self.assertEqual(p.refresh()['status'],'PENDING')
                self.assertFalse((p.OUT/'scenes').exists())
                self.assertFalse((p.OUT/'ready.json').exists())
                with self.assertRaises(ValueError):
                    sim.protocol()
                p.put(p.OUT/'source_lock.json',{})
                with self.assertRaises(ValueError):
                    p.refresh()

    def test_adapter(self):
        with tempfile.TemporaryDirectory(dir=p.HERE/'verify/tmp') as tmp:
            d=Path(tmp)
            with patch.object(sim,'protocol',return_value={'counts':[2]*100}),patch.object(p,'OUT',d/'local'):
                scene=self.cold[0]
                p.put(p.OUT/'index.json',p.envelope({'000-000':p.digest(scene)}))
                p.put(p.OUT/'scenes/000-000.json',p.envelope(scene))
                self.assertEqual(sim.counts(),[2]*100)
                self.assertEqual(sim.check_scene('000-000',scene),p.digest(scene))
                for name,value in [('000-000',self.cold[1]),('000-002',scene),('100-000',scene)]:
                    with self.assertRaises(ValueError):
                        sim.check_scene(name,value)
                device=p.raw(p.A/'checks/devices.json')[0]
                env=sim.prepare(d/'runtime',device)
                self.assertEqual(env['R13_SIM_UUID'],device['uuid'])
                self.assertEqual(env['R13_FULL_SCENES'],str(p.OUT/'scenes'))
                self.assertTrue((d/'runtime/src/bridge.py').samefile(p.HERE/'simulator.py'))
                self.assertTrue((d/'runtime/src/twin_env.sh').samefile(p.B/'eval_lease/sim_env.sh'))
                self.assertTrue((d/'runtime/env/twin/bin/python').samefile(p.ENV))

if __name__ == '__main__':
    os.umask(0o077)
    unittest.main(verbosity=2)
