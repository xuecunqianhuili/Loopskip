"""CPU-only T5 ledger fixtures. All files are simulated in memory."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import textaudit19 as t


class TextAudit(unittest.TestCase):
    def put(self, path, value, seal=True):
        obj = dict(data=value,sha256=t.sig(value)) if seal else value
        self.files[path] = json.dumps(obj).encode()

    def setUp(self):
        files = self.files = {}
        def open_memory(path,mode,**_):
            self.assertEqual(mode,'rb')
            if path not in files:
                raise FileNotFoundError(path)
            return BytesIO(files[path])
        for mock in (patch.object(t,'A',Path('/fixture/gr1_fresh')),
                     patch.object(Path,'open',open_memory),
                     patch.object(Path,'exists',lambda path:path in files),
                     patch.object(Path,'glob',lambda root,glob:(p for p in files if p.match(str(root/glob))))):
            mock.start()
            self.addCleanup(mock.stop)
        code = {}
        for name in ('textserver19.py','request19.py'):
            source = t.A/'src'/name
            files[source] = name.encode()
            code[name] = t.sha(source)
        stamp = '2025-01-01T00:00:00+00:00'
        self.release = dict(code=code,mode='native',status='READY')
        self.put(t.A/'control/RELEASE.json',self.release)
        gate = dict(domain=t.DOMAIN,status='PASS',device=dict(uuid='GPU-T5'))
        self.put(t.A/'checks'/t.DOMAIN/'gates/GPU-T5.json',gate,False)
        self.ready = dict(uuid='GPU-T5',instance='b'*32,pid=101,birth='12345',entry=code['textserver19.py'],gate=t.sig(gate),
                          B=1,domain=t.DOMAIN,started=stamp,protocol='R19AT5v1',memo=False)
        self.log = t.A/'logs'/(t.DOMAIN+'-text----1.log')
        self.put(t.A/'control/history'/(self.log.stem+'.json'),
                 dict(log=str(self.log),worker_pid=101,device={'uuid':'GPU-T5'},campaign='gr1_fresh',
                      stop=1735689610.0),False)
        self.checks = t.A/'checks'/t.DOMAIN
        self.item = dict(domain=t.DOMAIN,stage='score',case='P42',cell=0,start=0,stop=5)
        self.lane = dict(code=code,B=1,pid=123,uid='GPU-policy',mode='native',gate='a'*64,items=[self.item],
                         remote=True,resident=False,release=t.sig(self.release),time=stamp,
                         text_server=deepcopy(self.ready),text_instance=self.ready['instance'])
        scene = dict(instruction='unlocked_waist: open the drawer')
        prompt = "A video recorded from a robot's point of view executing the following instruction: "+scene['instruction']
        digest = sha256(prompt.encode()).hexdigest()
        self.path = t.A/'results'/t.DOMAIN/'P42/rows/000-000.json'
        self.put(t.A/'results'/t.DOMAIN/'scenes'/self.path.name,scene)
        output = [dict(dtype='torch.bfloat16',shape=[128,4096],sha256='3'*64),
                  dict(dtype='torch.bool',shape=[128],sha256='4'*64)]
        self.put(self.checks/'static_instruction_equivalence.json',
                 dict(proof=[dict(prompt=t.sig(prompt),independent=output,repeat=output)]))
        plans = []
        lines = ['T5_READY '+json.dumps(self.ready)]
        for rid in (1,2,3):
            pid = 999 if rid==1 else 123
            nonce = f'{rid:032x}'
            lines.append(f'T5 {rid} {pid} {nonce} {rid*1000000} {digest} ' + '5'*64)
            if rid==1:  # a non-scored preflight
                continue
            proof = {k:self.ready[k] for k in ('uuid','instance','pid','birth','entry')}
            proof.update(request_id=rid,nonce=nonce,encode_s=rid/1000,round_trip_s=.009,
                         prompt_sha256=digest,output_sha256='5'*64,output=deepcopy(output))
            plans.append(dict(remote_text=proof,lane=0,t5_calls=1,request_src=code['request19.py'],
                              queue_s=.005,prepare_text_s=.01,service_s=.03,seconds=.046))
        files[self.log] = ('\n'.join(lines)+'\n').encode()
        self.row = dict(round='gr1_fresh',domain=t.DOMAIN,route='E-P42',id=self.path.stem,cell=0,
                        trial_index=0,plans=plans,trial=scene,scene_digest=t.sig(scene),producer_pid=123,
                        hardware={'uuid':'GPU-policy'},gate='a'*64,graph_replays=2,queries=2,
                        finished_s=1735689602.,render_mode='native')

    def commit(self):
        token = t.sig(self.lane)
        self.put(self.checks/'lanes'/(token+'.json'),self.lane)
        self.row['server_nonce'] = token
        for p in self.row['plans']:
            p['lane_receipt'] = token
        self.put(self.path,self.row)

    def test_zero_only_pilot_and_previous_round(self):
        self.files[self.checks/'pilot/test.json'] = b'ignored'
        self.files[t.A.parent/'results'/t.DOMAIN/'P42/rows/000-000.json'] = b'ignored'
        self.assertEqual(t.verify_all()['rows'],0)
        self.files.pop(self.log)
        self.assertEqual(t.verify_all()['servers'],{})

    def test_formal(self):
        self.commit()
        a = t.verify_all()
        self.assertEqual((a['remote_rows'],a['remote_requests'],a['independent_hash_matches']),(1,2,2))
        self.assertAlmostEqual(a['timings']['encode_s']['p50'],.0025)
        self.assertAlmostEqual(a['timings']['round_trip_minus_encode_s']['mean'],.0065)
        self.assertAlmostEqual(a['timings']['policy_queue_s']['p95'],.005)
        server = a['servers'][self.ready['instance']]
        self.assertEqual(server['unmatched_log_requests'],1)
        self.assertAlmostEqual(server['logged_requests_per_wall_s'],.3)
        self.assertAlmostEqual(server['formal_requests_per_wall_s'],.2)

    def test_local_only(self):
        self.lane.update(remote=False,resident=True,text_instance=None,text_server=None)
        for p in self.row['plans']:
            del p['remote_text']
            p['placement'] = 'resident'
        self.commit()
        a = t.verify_all()
        self.assertEqual((a['local_rows'],a['local_requests'],a['remote_requests']),(1,2,0))

    def test_restarted_server_id_reset_and_global_nonce(self):
        self.commit()
        new = dict(self.ready,pid=102,birth='12347',instance='f'*32)
        self.lane.update(text_server=new,text_instance=new['instance'])
        self.path = self.path.with_name('000-001.json')
        self.put(t.A/'results'/t.DOMAIN/'scenes'/self.path.name,self.row['trial'])
        self.row.update(id=self.path.stem,trial_index=1)
        log = self.log.with_name(t.DOMAIN+'-text----2.log')
        lines = self.files[self.log].decode().splitlines()
        lines[0] = 'T5_READY '+json.dumps(new)
        for i in (1,2,3):
            nonce = f'{10+i:032x}'
            lines[i] = lines[i].replace(f'{i:032x}',nonce)
            if i>1:
                self.row['plans'][i-2]['remote_text'].update(
                    nonce=nonce,pid=new['pid'],birth=new['birth'],instance=new['instance'])
        self.put(t.A/'control/text_ready.json',new,False)
        self.files[log] = ('\n'.join(lines)+'\n').encode()
        self.commit()
        with patch.object(t.time,'time',return_value=1735689620.):
            a = t.verify_all()
        self.assertEqual((len(a['servers']),a['remote_requests']),(2,4))
        self.assertAlmostEqual(a['servers'][new['instance']]['formal_requests_per_wall_s'],.1)
        self.files[log] = self.files[log].replace(f'{11:032x}'.encode(),f'{1:032x}'.encode())
        with self.assertRaisesRegex(ValueError,'duplicate nonce'):
            t.verify_all()

    def test_duplicate_across_rows(self):
        self.commit()
        self.path = self.path.with_name('000-001.json')
        self.put(t.A/'results'/t.DOMAIN/'scenes'/self.path.name,self.row['trial'])
        self.row.update(id=self.path.stem,trial_index=1)
        self.commit()
        with self.assertRaisesRegex(ValueError,'duplicate'):
            t.verify_all()

    def test_bad_proofs(self):
        original = self.row['plans'][0]['remote_text']
        for field,bad in [('pid',102),('entry','1'*64),('birth','777'),('uuid','GPU-unknown'),
                          ('request_id',3),('nonce',f'{3:032x}'),('output_sha256','1'*64),
                          ('prompt_sha256','2'*64),('encode_s',.001),('round_trip_s',.2)]:
            with self.subTest(field=field):
                self.row['plans'][0]['remote_text'] = dict(original,**{field:bad})
                self.commit()
                with self.assertRaises(ValueError):
                    t.verify_all()
        for index,field,bad in [(0,'shape',[128]),(1,'dtype','torch.uint8'),(0,'sha256','0'*64)]:
            with self.subTest(field=field):
                changed = deepcopy(original)
                changed['output'][index][field] = bad
                self.row['plans'][0]['remote_text'] = changed
                self.commit()
                with self.assertRaises(ValueError):
                    t.verify_all()

    def test_foreign_lane(self):
        for data,key,bad in [(self.item,'stage','pilot'),(self.lane,'text_instance','0'*32),
                             (self.lane['text_server'],'B',4),(self.row,'round','old'),
                             (self.row,'producer_pid',999),(self.row['trial'],'instruction','swapped')]:
            old = data[key]
            data[key] = bad
            with self.subTest(key=key):
                self.commit()
                with self.assertRaises(ValueError):
                    t.verify_all()
            data[key] = old

    def test_missing_changed_and_reused_log(self):
        self.commit()
        raw = self.files[self.log]
        for altered in (raw[:raw.rfind(b'T5 3')],raw.replace(b'T5 2 123',b'T5 2 124'),
                        raw.replace(b'T5 2 ',b'T5 1 '),raw.replace(b'0'*31+b'1 ',b'0'*31+b'2 ')):
            self.files[self.log] = altered
            with self.assertRaises(ValueError):
                t.verify_all()
        del self.files[self.log]
        with self.assertRaises(ValueError):
            t.verify_all()

    def test_broken_signature(self):
        self.commit()
        self.files[self.path] = self.files[self.path].replace(b'gr1_fresh',b'gr1_forge')
        with self.assertRaises(ValueError):
            t.verify_all()


if __name__=='__main__':
    unittest.main()
