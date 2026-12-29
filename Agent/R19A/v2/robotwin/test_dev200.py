"""CPU only. Simulate corruptions in disposable fixtures under robotwin/tmp."""
import contextlib
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import freeze19 as release
import selection19
import pose19
import simulator
from runtime19 import p, isolated


@contextlib.contextmanager
def fixture():
    with tempfile.TemporaryDirectory(dir=p.HERE/'tmp',prefix='cpu-test-only-') as tmp:
        root=Path(tmp)
        out=root/'dummy'
        status=root/'progress.json'
        with patch.multiple(p,OUT=out,DEV=out,PUB=root/'protocol.json'), \
             patch.multiple(release,READY=out/'READY.json',MANIFEST=out/'manifest.jsonl',
                            PROTOCOL=out/'definition.json',LABELS=out/'layout.json',STATUS=status), \
             patch.object(selection19,'STATUS',status),patch.object(simulator,'p',p):
            assert root in p.PUB.parents and root in release.READY.parents and root in selection19.STATUS.parents
            yield root


class TestDev200(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        protocol,cls.rows=p.layout()
        cls.capture=[p.signed(p.OUT/'screen'/(p.key(0,i)+'.json')) for i in range(2)]
        cls.native=protocol
        cls.old=[a['scene'] for a in cls.capture]

    def test_trusted(self):
        with fixture():
            rows,scenes,counts=selection19.scan()
            self.assertEqual(rows,self.rows)
            self.assertEqual(counts,[2]+[0]*99)
            self.assertEqual(list(scenes.values()),self.old)
            self.assertEqual(sorted(s['scene_seed'] for s in self.old),[4300001,4300003])
            self.assertEqual(len(rows),200)
            self.assertEqual([row['condition'] for row in rows],['clean','clean','randomized','randomized']*50)
            self.assertEqual(len({t['task'] for t in rows}),50)
            release.pending(rows)
            self.assertEqual(p.raw(p.PUB)['status'],'PENDING')
            self.assertEqual(len(p.signed(release.LABELS)),200)
            with self.assertRaises(ValueError):
                release.freeze(rows,scenes,counts)
            with self.assertRaises(ValueError):
                simulator.protocol()

    def test_bad_scene(self):
        for i,s in enumerate(self.old):
            prev=self.old[0] if i else None
            p.validate_scene(self.rows[i],s,prev)
            for k in ('scene_seed','instruction','initial_id','step_limit'):
                with self.assertRaises(ValueError):
                    p.validate_scene(self.rows[i],dict(s,**{k:'tampered'}),prev)
            for key,value in [('rejected',[]),('previous','a'*64)]:
                bad=deepcopy(s)
                r=bad['replay']
                del r['chain']
                r[key]=value
                r['chain']=p.digest(r)
                with self.assertRaises(ValueError):
                    p.validate_scene(self.rows[i],bad,prev)
            bad=deepcopy(s)
            bad['fields']['joint_action']['vector'][2]='0'*64
            with self.assertRaises(ValueError):
                p.validate_scene(self.rows[i],bad,prev)

    def test_guard(self):
        def candidate(script,env,args,seed,i,draw):
            s=self.old[i]
            if seed in s['replay']['rejected']:
                return None
            draw.update(s['replay']['draw'])
            return s['instruction']
        adapter=SimpleNamespace(_candidate=candidate,_fingerprint=lambda env:env)
        simulator._install_guard(adapter,self.old)
        for i,s in enumerate(self.old):
            for seed in s['replay']['rejected']+[s['scene_seed']]:
                text=adapter._candidate(None,s['initial_id'],{},seed,i,{})
                self.assertEqual(text,s['instruction'] if s['scene_seed']==seed else None)
        with self.assertRaises(ValueError):
            adapter._candidate(None,None,None,4300004,2,{})

    def test_root_collision(self):
        a,b=deepcopy(self.old)
        b['initial_id']=a['initial_id']
        with fixture():
            poses=lambda x:[[x,.2,.8,1.,0.,0.,0.]]
            for i,(x,s) in enumerate([(-.1,a),(-.05,b)]):
                k=p.key(32,i)
                p.put(pose19.path(p,k),selection19.envelope(dict(**pose19.address(p,k,s),roots=poses(x))))
            pose19.distinct(p,'032-000','032-001',a,b)
            with self.assertRaises(ValueError):
                pose19.distinct(p,'032-000','032-001',a,dict(b,scene_seed=a['scene_seed']))
            with patch.object(pose19,'read',return_value=poses(-.1)):
                with self.assertRaises(ValueError):
                    pose19.distinct(p,'032-000','032-001',a,b)
            with patch.object(pose19,'read',side_effect=[poses(-.1),poses(-.05)]):
                with self.assertRaises(ValueError):
                    pose19.distinct(p,'032-000','032-001',a,dict(b,initial_obs=a['initial_obs']))

    def test_release(self):
        with fixture() as root:
            scenes={}
            for row in self.rows:
                c,i=row['cell'],row['trial']
                name=p.key(c,i)
                rec=deepcopy(self.capture[i])
                rec.update(key=name,origin='TEST_ONLY')
                scene=rec['scene']
                scene['step_limit']=row['limit']
                r=scene['replay']
                del r['chain']
                r.update(task=row['task'],condition='demo_'+row['condition'],
                         previous=scenes[p.key(c,0)]['replay']['chain'] if i else None)
                r['chain']=p.digest(r)
                if c>=32:
                    detail=dict(**pose19.address(p,name,scene),roots=[[float(i),.1,.8,1.,0.,0.,0.]])
                    p.put(pose19.path(p,name),selection19.envelope(detail))
                scenes[name]=scene
                p.put(p.OUT/'screen'/(name+'.json'),selection19.envelope(rec))
            fresh=patch.object(release,'scan',return_value=(self.rows,scenes,[2]*100))
            fresh.start()
            self.addCleanup(fresh.stop)
            result=release.freeze(self.rows,scenes,[2]*100)
            self.assertEqual(result['status'],'READY')
            self.assertEqual(len(release.MANIFEST.read_bytes().splitlines()),200)
            self.assertEqual(result,release.freeze(self.rows,scenes,[2]*100))
            self.assertEqual(simulator.counts(),[2]*100)
            self.assertEqual(simulator.check_scene('000-000',self.old[0]),p.digest(self.old[0]))
            with self.assertRaises(ValueError):
                simulator.check_scene('000-000',self.old[1])
            device=p.raw(p.A/'checks/devices.json')[0]
            env=simulator.prepare(root/'sandbox',device)
            self.assertEqual(env['R13_SIM_UUID'],device['uuid'])
            self.assertTrue((root/'sandbox/src/bridge.py').samefile(p.HERE/'simulator.py'))
            self.assertTrue((root/'sandbox/src/twin_env.sh').samefile(p.B/'eval_lease/sim_env.sh'))
            self.assertTrue((root/'sandbox/env/twin/bin/python').samefile(p.ENV))
            release.MANIFEST.write_bytes(b'only tampered inside the private test folder')
            with self.assertRaises(ValueError):
                simulator.protocol()
            with self.assertRaises(ValueError):
                release.freeze(self.rows,scenes,[2]*100)

if __name__=='__main__':
    os.umask(0o077)
    unittest.main(verbosity=2)
